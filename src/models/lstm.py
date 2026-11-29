"""LSTM forecaster for the multi-horizon targets (PyTorch)."""
import torch
from torch import nn

from src.utils.split import Split


class LSTMForecaster(nn.Module):
    """Last L days (batch, L, n_features) -> one output per lead time (batch, horizon).

    horizon is the number of outputs: 30 for one target, 60 for temperature + rain together.
    cell="rnn" or "gru" swaps the recurrent layer (notebooks/rnn.ipynb compares the three).

    Regularized as in notebooks/LSTM_2.ipynb: Gaussian noise on the inputs (training only) and dropout
    on the last hidden state. L2 comes from the optimizer (weight_decay in src.train_lstm.fit).
    Inputs must be standardized, so that noise=0.1 means 0.1 standard deviations.

    positive=True ends with a softplus, for precipitation amounts (use nn.PoissonNLLLoss(log_input=False)).
    init_bias starts the outputs at climatology: logit(wet-day rate) for a rain/no-rain model trained on
    logits, np.log(np.expm1(mean_tp)) for amounts with positive=True.
    """

    CELLS = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}

    def __init__(self, n_features, hidden=32, horizon=Split.HORIZON, num_layers=1,
                 noise=0.1, dropout=0.3, positive=False, init_bias=None, cell="lstm"):
        super().__init__()
        self.noise = noise
        self.positive = positive
        # the recurrent layer's own dropout only acts between stacked layers, hence the separate Dropout below
        self.rnn = self.CELLS[cell](n_features, hidden, num_layers=num_layers, batch_first=True,
                                    dropout=dropout if num_layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, horizon)
        if init_bias is not None:
            nn.init.constant_(self.head.bias, float(init_bias))

    def forward(self, x):
        if self.training and self.noise:
            x = x + self.noise * torch.randn_like(x)
        out, _ = self.rnn(x)
        y = self.head(self.drop(out[:, -1]))
        return nn.functional.softplus(y) if self.positive else y
