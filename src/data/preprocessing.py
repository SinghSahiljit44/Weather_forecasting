import pandas as pd
import numpy as np

from pathlib import Path
from src.utils.split import Split
from src.data.dataset import DATA_DIR
from sklearn.linear_model import LinearRegression

DAILY_PATH = DATA_DIR / "processed" / "foggia_daily.parquet"

TEMP_VARS = ["t2m", "skt", "stl1", "stl2", "stl3", "stl4"]

SOIL_MOIST_VARS = ["swvl1", "swvl2", "swvl3", "swvl4"]

INSTANT_VARS = TEMP_VARS + SOIL_MOIST_VARS

ACCUM_VARS = ["tp", "e", "pev"]

COLUMNS = (
    ["t2m_mean", "t2m_min", "t2m_max"]
    + [f"{v}_mm" for v in ACCUM_VARS]
    + [f"{v}_mean" for v in INSTANT_VARS if v != "t2m"]
)

WET_MM = 1.0  # a "wet day" has at least 1 mm: ERA5-Land reports some drizzle on about half of the days

'''
RICORDARSI NEI NOTEBOOK QUESTO
split = get_split()
split.define_target("t2m_anom")                  # instead of "t2m_mean"
(X_tr, Y_tr), (X_va, Y_va), (X_te, Y_te) = split.get(split.get_features())

model.fit(X_tr, Y_tr)
clim_te = climatology_at_leads(split, X_te.index)
pred_te = model.predict(X_te) + clim_te.to_numpy()   # forecast in °C
Y_te_c = Y_te + clim_te                              # true t2m_mean at t+h, for metrics_table
'''

def climatology(series, trend=False, k=3, train_end=Split.TRAIN_END):
    """Smooth seasonal cycle (k annual harmonics) + optional linear trend, fitted on the train years only."""
    doy = series.index.day_of_year.to_numpy()
    cols = [np.ones(len(series))]
    if trend:
        cols.append(series.index.year.to_numpy() + (doy - 1) / 365.25 - 2000)  # years since 2000
    for j in range(1, k + 1):
        angle = 2 * np.pi * j * doy / 365.25
        cols += [np.sin(angle), np.cos(angle)]
    X = np.column_stack(cols)
    train = series.index.year <= train_end
    fit = LinearRegression(fit_intercept=False).fit(X[train], series[train])
    return pd.Series(fit.predict(X), index=series.index)

def climatology_at_leads(split, index, col="t2m_clim"):
    """Climatology at t+1..t+H for each origin in index: add it to an anomaly forecast to get °C."""
    clim = split.df[col]
    return pd.DataFrame({h: clim.shift(-h) for h in split.horizons}).loc[index]


def lead_weights(series, horizon=Split.HORIZON, floor=0.02, train_end=Split.TRAIN_END):
    """Loss weight for each lead time h = 1..horizon (mean 1): w_h ∝ rho_h² + floor.

    rho_h is the lag-h autocorrelation of the target on the train years, so rho_h² is roughly the share
    of the variance at lead h that today's value can explain (see notebooks/LSTM_2.ipynb, section 5).
    Pass a deseasonalized series: split.df["t2m_anom"], np.log1p(split.df["tp_mm"]) or split.df["tp_wet"].
    Not the raw t2m_mean: the seasons give it rho ≈ 1 at every lead, and the weights would come out flat.
    """
    train = series[series.index.year <= train_end]
    rho = np.array([train.autocorr(h) for h in range(1, horizon + 1)])
    w = rho ** 2 + floor
    return (w / w.mean()).astype("float32")

def _daily_instantaneous(df):
    daily = df[INSTANT_VARS].resample("D").mean()
    daily = daily.rename(columns={v: f"{v}_mean" for v in INSTANT_VARS})
    daily["t2m_min"] = df["t2m"].resample("D").min()
    daily["t2m_max"] = df["t2m"].resample("D").max()
    return daily


def _daily_accumulated(df):
    midnight = df.loc[df.index.hour == 0, ACCUM_VARS]
    daily = midnight.set_axis(midnight.index.normalize() - pd.Timedelta(days=1))
    return daily.rename(columns={v: f"{v}_mm" for v in ACCUM_VARS})


def hourly_to_daily(df):
    df = df.sort_index()
    daily = _daily_instantaneous(df).join(_daily_accumulated(df), how="inner")
    daily = daily.dropna() # last day is dropped, also first day
    daily.index.name = "date"
    return daily[COLUMNS]

def save_daily(df, path=DAILY_PATH):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)


def load_daily(path=DAILY_PATH):
    return pd.read_parquet(path)

def get_split(t2m_lags=0, tp_lags=0, roll_windows=(7, 30), wet_threshold_mm=WET_MM):
    """Features at each forecast origin t, wrapped in a Split (targets: t2m_mean, t2m_anom, tp_mm, tp_wet).

    Lags are off by default: they add nothing beyond today's values (notebooks/LSTM_2.ipynb, section 2).
    The parameters stay for experiments, e.g. baselines/optuna_svr.ipynb tunes them.
    The warming trend lives in t2m_clim (fitted on 1990-2017, not a feature) instead of a `year` feature.
    """
    data = load_daily()

    # Seasonality
    doy = data.index.day_of_year
    data["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    data["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)

    # Lags (off by default): values of the previous days
    for k in range(1, t2m_lags + 1):
        data[f"t2m_lag{k}"] = data["t2m_mean"].shift(k)
    for k in range(1, tp_lags + 1):
        data[f"tp_mm_lag{k}"] = data["tp_mm"].shift(k)

    # Moving averages over the last w days, including t
    for w in roll_windows:
        data[f"t2m_roll{w}"] = data["t2m_mean"].rolling(w).mean()
        data[f"tp_log_sum{w}"] = np.log1p(data["tp_mm"].rolling(w).sum())  # log1p: rain sums are very skewed
    
    # Trend: explicit climatology (seasonal cycle + linear warming), fitted on 1990-2017 only
    data["t2m_clim"] = climatology(data["t2m_mean"], trend=True)
    data["t2m_anom"] = data["t2m_mean"] - data["t2m_clim"]

    # Rain: log1p tames the storms for neural networks (+0.8 points of rain/no-rain skill at day 1 for the LSTM).
    # Counts of wet days and the 7/30-day maximum were tested too: they add nothing.
    data["tp_log1p"] = np.log1p(data["tp_mm"])
    data["tp_wet"] = (data["tp_mm"] >= wet_threshold_mm).astype("float32")

    features = [c for c in data.columns if c != "t2m_clim"]
    return Split(data, features)

def get_joint_data(t2m_lags=0, tp_lags=0, t2m_target="t2m_mean"):
    """(X, y) for train / val / test with both targets: 30 columns of temperature, then 30 of tp_mm.

    t2m_target="t2m_anom" gives the temperature anomaly instead of °C: add the climatology back with
    climatology_at_leads(get_split(), X.index) (it is fitted on 1990-2017, so every call gives the same one).
    """
    split = get_split(t2m_lags=t2m_lags, tp_lags=tp_lags)
    features = split.get_features()

    split.define_target(t2m_target)
    (X_train, yt_train), (X_val, yt_val), (X_test, yt_test) = split.get(features)
    split.define_target("tp_mm")
    (_, yp_train), (_, yp_val), (_, yp_test) = split.get(features)

    y_train = pd.concat({t2m_target: yt_train, "tp_mm": yp_train}, axis=1)
    y_val   = pd.concat({t2m_target: yt_val,   "tp_mm": yp_val},   axis=1)
    y_test  = pd.concat({t2m_target: yt_test,  "tp_mm": yp_test},  axis=1)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)