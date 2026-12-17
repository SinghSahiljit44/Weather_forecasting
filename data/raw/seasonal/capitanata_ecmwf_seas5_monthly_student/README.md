# Capitanata (Foggia) — Compact Monthly ECMWF SEAS5.1 Seasonal Forecasts (Student Data)

Compact ensemble-summary seasonal weather forecasts from **ECMWF SEAS5.1 (System 5.1, Copernicus C3S)** for the single `1.0° × 1.0°` grid cell centered directly over **Foggia / Capitanata (`41.5°N, 15.5°E`)**, covering **`1993-01` through `2025-12`** (`396` monthly initializations, leads `1–3`).

Designed to merge 1-to-1 with monthly historical ERA5-Land weather observations for sequence models (such as an LSTM) predicting future monthly temperature (`t2m`) and precipitation (`tp`).

---

## Files

| File | Format | Size | Contents |
| --- | --- | --- | --- |
| `capitanata_ecmwf_seas5_monthly_1993_2025.csv` | CSV (UTF-8) | ~44 KB | `396` rows × `16` columns (human-readable, rounded to 4 decimals) |
| `capitanata_ecmwf_seas5_monthly_1993_2025.parquet` | Apache Parquet (`zstd`) | ~50 KB | Identical `396` × `16` table at full `float64` precision |
| `example_usage.py` | Python script | ~3 KB | Minimal zero-leakage merge & LSTM windowing demo |
| `README.md` | Markdown | — | Schema, lead-month alignment, and modeling caveats |

---

## Spatial Coverage & Ensemble Source

- **Forecast system:** ECMWF SEAS5 (`system=51`) via Copernicus Climate Data Store (C3S monthly seasonal forecasts).
- **Grid cell:** Single native `1.0° × 1.0°` cell at **`41.5°N, 15.5°E`** (covering `41.0°N–42.0°N, 15.0°E–16.0°E`, directly over Foggia at `41.46°N, 15.55°E`).
- **Time span:** **`1993-01-01` to `2025-12-01`** (`396` consecutive monthly initializations on the 1st of each month at `00:00 UTC`).
- **Ensemble size (`n_members`):**
  - `1993–2016` (hindcast block): **25 members** per initialization.
  - `2017–2025` (operational block): **51 members** per initialization.
  - Note: Because `n_members` jumps from `25` to `51` in `2017`, ensemble standard deviations (`*_std_*`) use unbiased sample SD (`ddof=1`).

---

## Column Dictionary (`16` Columns)

### Forecast Index (`4` columns)
| Column | Type / Units | Description |
| --- | --- | --- |
| `init_date` | `YYYY-MM-01` | Initialization date (1st of month `00:00 UTC`) |
| `init_year` | `int` (`1993..2025`) | Calendar year of initialization |
| `init_month` | `int` (`1..12`) | Calendar month of initialization |
| `n_members` | `int` (`25` or `51`) | Number of ECMWF ensemble members used (`25` for `1993–2016`, `51` for `2017–2025`) |

### Forecast Features (`12` columns = 2 variables × 2 stats × 3 lead months)
For each lead index `k ∈ {1, 2, 3}`:

| Column | Units | Definition |
| --- | --- | --- |
| `tp_mean_l{k}_mm` | `mm/month` | Ensemble mean of total calendar-month precipitation (`tprate * 86400 * 1000 * days_in_valid_month`) |
| `tp_std_l{k}_mm` | `mm/month` | Ensemble sample standard deviation (`ddof=1`) of monthly precipitation across members |
| `t2m_mean_l{k}_c` | `°C` | Ensemble mean of 2m air temperature (`K -> °C`) |
| `t2m_std_l{k}_c` | `°C` | Ensemble sample standard deviation (`ddof=1`) of monthly 2m air temperature across members |

---

## Crucial: Lead-Month Alignment & Avoiding Look-Ahead Leakage

### 1. What does `l1`, `l2`, `l3` mean?
Following C3S monthly convention, for a forecast row with **`init_date = YYYY-MM-01`**:
- **`l1`** = valid month **`YYYY-MM`** (the initialization month itself; C3S `forecastMonth = 1`)
- **`l2`** = valid month **`YYYY-(MM+1)`** (next calendar month ahead; C3S `forecastMonth = 2`)
- **`l3`** = valid month **`YYYY-(MM+2)`** (two months ahead; C3S `forecastMonth = 3`)

**Concrete example (`init_date = 2020-03-01`):**
- `tp_mean_l1_mm`, `t2m_mean_l1_c` predict **March 2020**
- `tp_mean_l2_mm`, `t2m_mean_l2_c` predict **April 2020**
- `tp_mean_l3_mm`, `t2m_mean_l3_c` predict **May 2020**

### 2. How to wire into an LSTM predicting Month `t`
Suppose your observed ERA5 history goes up through **month `t - 1`** (for example, observed weather up to February 2020), and you want to predict **month `t`** (March 2020) or **month `t + 1`** (April 2020):

- **Operational release schedule caveat:** ECMWF SEAS5 initialized on `YYYY-MM-01 00:00 UTC` is released operationally on the **5th of that month at 12:00 UTC**.
  - If your LSTM makes a forecast **after March 5** to predict **March (`t`)**, you may safely use the **`2020-03-01` row (`l1` for March, `l2` for April, `l3` for May)**.
  - If your LSTM makes a forecast **at the end of February / start of March (before March 5)** to predict **March (`t`)**, use the **`2020-02-01` row's `l2` features** (issued Feb 5, predicting March) and `l3` for April.
- **Fit scalers & bias correction on the training split only:** Wait to compute standardization (`StandardScaler`) or seasonal anomaly statistics strictly on the training period (`init_year <= train_end_year`) before transforming validation/test years.

---

## Coarse-Scale Context (vs. ERA5-Land Capitanata)

Because `1.0° × 1.0°` (~85 km × 111 km) smooths Apennine–Adriatic land/topography differences compared to `0.1°` ERA5-Land over the Capitanata consortium boundary (`1993–2025`):
- **`t2m` (`°C`):** Has a systematic **`~-1.4 °C` cold bias** (`-1.37 °C` at `l1`, `-1.44 °C` at `l2`, `-1.42 °C` at `l3`), while monthly temperature anomaly correlation remains informative across all three leads (`0.64` at `l1`, `0.37` at `l2`, `0.35` at `l3`).
- **`tp` (`mm/month`):** Has a slight dry bias (`-1.3` to `-5.4 mm/month`), strong seasonal skill at `l1` (`anom_r = 0.45`), and noisy linear precipitation anomaly skill at `l2–l3` (`~0`), where **`tp_std_l*`** provides valuable ensemble uncertainty context.

This is precisely why feeding these raw features alongside your observed ERA5 sequence into an LSTM (with train-only scaling/bias correction) works cleanly.

---

## Quick Start (Python)

```python
import pandas as pd

fc = pd.read_csv("capitanata_ecmwf_seas5_monthly_1993_2025.csv", parse_dates=["init_date"])
# Or: fc = pd.read_parquet("capitanata_ecmwf_seas5_monthly_1993_2025.parquet")

print(fc.shape)  # (396, 16)
print(fc[fc["init_date"] == "2020-03-01"].T)
```

See [example_usage.py](example_usage.py) for a full runnable example showing how to align `fc` with an observed monthly ERA5 DataFrame to build `(X_past_era5, X_seas5_future, y_target)` tensors without look-ahead leakage.
