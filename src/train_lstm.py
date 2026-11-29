"""Training helpers for the forecasters: lead-weighted loss and early stopping.

Why each piece is there: notebooks/LSTM_2.ipynb, sections 5-6. Typical use with PyTorch
(notebooks/rnn.ipynb is the full example):

    from src.data.preprocessing import get_split, lead_weights
    from src.models.lstm import LSTMForecaster
    from src.train_lstm import LeadWeighted, fit

    loss_fn = LeadWeighted(nn.MSELoss(reduction="none"), lead_weights(split.df["t2m_anom"]))
    model, history = fit(LSTMForecaster(n_features), train_loader, val_loader, loss_fn)
"""
import copy

import numpy as np
import torch
from torch import nn


class LeadWeighted(nn.Module):
    """Weights an elementwise loss per lead time.

    base_loss must use reduction="none": nn.MSELoss (temperature), nn.BCEWithLogitsLoss (rain yes/no)
    or nn.PoissonNLLLoss(log_input=False) (rain amount). weights: src.data.preprocessing.lead_weights().
    """

    def __init__(self, base_loss, weights):
        super().__init__()
        self.base = base_loss
        self.register_buffer("w", torch.as_tensor(np.asarray(weights, dtype="float32")))  # follows .to(device)

    def forward(self, pred, target):  # pred, target: (batch, horizon)
        return (self.base(pred, target) * self.w).mean()


@torch.no_grad()
def evaluate(model, loader, loss_fn, device="cpu"):
    """Mean loss over a DataLoader, in eval mode (no input noise, no dropout)."""
    model.eval()
    total, n = 0.0, 0
    for xb, yb in loader:
        total += loss_fn(model(xb.to(device)), yb.to(device)).item() * len(xb)
        n += len(xb)
    return total / n


def fit(model, train_loader, val_loader, loss_fn, lr=1e-3, weight_decay=1e-4,
        max_epochs=200, patience=12, device="cpu", clip_grad_norm=None, trial=None, verbose=False):
    """AdamW (L2 through weight_decay), learning rate halved when the validation loss stalls,
    early stopping after `patience` epochs without improvement, best weights restored.

    Validation uses the same loss_fn: with lead weights, early stopping watches the predictable leads
    instead of the 20+ lead times nobody can predict. Returns (model, history).

    clip_grad_norm: clip the gradient norm at this value (helps vanilla RNNs).
    trial: an Optuna trial; the validation loss is reported every epoch and bad trials are pruned.
    """
    model.to(device)
    loss_fn.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5, min_lr=1e-5)
    history = {"loss": [], "val_loss": []}
    best, best_state, wait = float("inf"), None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if clip_grad_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            opt.step()
            total, n = total + loss.item() * len(xb), n + len(xb)
        val = evaluate(model, val_loader, loss_fn, device)
        history["loss"].append(total / n)
        history["val_loss"].append(val)
        sched.step(val)
        if verbose:
            print(f"epoch {epoch:3d}  loss {total / n:.4f}  val_loss {val:.4f}")
        if trial is not None:
            trial.report(val, step=epoch)
            if trial.should_prune():
                import optuna  # imported here: only Optuna users need it

                raise optuna.TrialPruned()
        if val < best:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def keras_weighted_loss(weights, kind="mse"):
    """Lead-weighted loss for Keras models (baselines/neural_network.ipynb).

    kind="mse", or "bce" for outputs after a sigmoid. With get_joint_data() the 60 outputs are the
    30 temperature leads then the 30 rain leads: pass np.concatenate([w_t2m, w_tp]) in that order.
    """
    import keras  # imported here: the PyTorch notebooks don't need Keras

    w = keras.ops.convert_to_tensor(np.asarray(weights, dtype="float32"))

    def loss(y_true, y_pred):
        if kind == "mse":
            err = keras.ops.square(y_true - y_pred)
        else:
            err = keras.ops.binary_crossentropy(y_true, y_pred)
        return keras.ops.mean(err * w, axis=-1)

    return loss
