#!/usr/bin/env python3
"""Minimal example: load Capitanata ECMWF SEAS5.1 monthly features and align with monthly ERA5 for LSTM training."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    csv_path = HERE / "capitanata_ecmwf_seas5_monthly_1993_2025.csv"
    pq_path = HERE / "capitanata_ecmwf_seas5_monthly_1993_2025.parquet"

    fc = pd.read_parquet(pq_path) if pq_path.exists() else pd.read_csv(csv_path)
    fc["init_date"] = pd.to_datetime(fc["init_date"])
    fc = fc.sort_values("init_date").reset_index(drop=True)

    print(f"Loaded SEAS5 features: shape={fc.shape}, range={fc['init_date'].min().date()} -> {fc['init_date'].max().date()}")

    # ------------------------------------------------------------------
    # Example 1: Inspect a single issue date (2020-03-01)
    # l1 = Mar 2020, l2 = Apr 2020, l3 = May 2020
    # ------------------------------------------------------------------
    sample = fc.loc[fc["init_date"] == "2020-03-01"].iloc[0]
    print(
        f"Init 2020-03-01 (n_members={int(sample['n_members'])}): "
        f"Mar l1={sample['tp_mean_l1_mm']:.1f}±{sample['tp_std_l1_mm']:.1f} mm, {sample['t2m_mean_l1_c']:.2f}°C | "
        f"Apr l2={sample['tp_mean_l2_mm']:.1f}±{sample['tp_std_l2_mm']:.1f} mm, {sample['t2m_mean_l2_c']:.2f}°C | "
        f"May l3={sample['tp_mean_l3_mm']:.1f}±{sample['tp_std_l3_mm']:.1f} mm, {sample['t2m_mean_l3_c']:.2f}°C"
    )

    # ------------------------------------------------------------------
    # Example 2: Zero-leakage LSTM window alignment with ERA5
    # Suppose target_month = init_date + 1 month (predicting next calendar month using l2,
    # while observing past L=6 ERA5 months ending at init_date - 1 month, plus l1..l3 issued on init_date).
    # ------------------------------------------------------------------
    era5_dates = pd.date_range("1990-01-01", "2025-12-01", freq="MS")
    rng = np.random.default_rng(42)
    era5_mock = pd.DataFrame({
        "date": era5_dates,
        "era5_tp_mm": np.maximum(0.0, 50.0 + 25.0 * np.sin(2 * np.pi * era5_dates.month / 12.0) + rng.normal(0, 15, len(era5_dates))),
        "era5_t2m_c": 15.0 - 9.0 * np.cos(2 * np.pi * era5_dates.month / 12.0) + rng.normal(0, 1.0, len(era5_dates)),
    })

    # Merge forecast features by setting target_date = init_date + 1 month (so forecast row predicts target_date via l2)
    fc_shifted = fc.copy()
    fc_shifted["target_date"] = fc_shifted["init_date"] + pd.DateOffset(months=1)
    era5_indexed = era5_mock.set_index("date")

    seas5_cols = [c for c in fc.columns if c.startswith(("tp_", "t2m_"))]
    lookback = 6
    X_obs, X_fc, Y_target, target_dates = [], [], [], []

    for _, row in fc_shifted.iterrows():
        t_date = row["target_date"]
        init_d = row["init_date"]
        if t_date not in era5_indexed.index:
            continue
        # Past ERA5 sequence: strictly before init_date (e.g., last 6 completed months prior to init month)
        obs_end = init_d - pd.DateOffset(months=1)
        obs_start = init_d - pd.DateOffset(months=lookback)
        past_slice = era5_indexed.loc[obs_start:obs_end, ["era5_tp_mm", "era5_t2m_c"]]
        if len(past_slice) != lookback:
            continue

        X_obs.append(past_slice.to_numpy(dtype=np.float32))
        X_fc.append(row[seas5_cols].to_numpy(dtype=np.float32))
        Y_target.append(era5_indexed.loc[t_date, ["era5_tp_mm", "era5_t2m_c"]].to_numpy(dtype=np.float32))
        target_dates.append(t_date)

    X_obs_arr = np.stack(X_obs)
    X_fc_arr = np.stack(X_fc)
    Y_arr = np.stack(Y_target)
    print(
        f"Built LSTM tensors (target = init_date + 1 mo): "
        f"X_obs={X_obs_arr.shape}, X_seas5={X_fc_arr.shape}, Y={Y_arr.shape}, "
        f"targets={target_dates[0].date()}..{target_dates[-1].date()}"
    )


if __name__ == "__main__":
    main()
