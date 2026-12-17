#!/usr/bin/env python3
"""Build ultra-compact Capitanata (Foggia cell 41.5N, 15.5E) ECMWF SEAS5.1 student dataset.

Extracts raw C3S monthly hindcasts (1993-2016, 25 members) and operational forecasts
(2017-2025, 51 members) from ECMWF System 5.1 for leads 1-3 at single 1.0 deg cell
(latitude=41.5, longitude=15.5), outputting wide CSV and Parquet tables (396 x 16).
"""
from __future__ import annotations

from calendar import monthrange
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

REPO_ROOT = Path(__file__).resolve().parents[3]
RAW_DIR = REPO_ROOT / "code_models/climate_forecasting_uncertainty/data/c3s_raw/ecmwf_sys51"
ERA5_PATH = REPO_ROOT / "code_models/climate_forecasting_uncertainty/outputs/data/era5_monthly_italy.parquet"
OUT_DIR = Path(__file__).resolve().parent

TARGET_LAT = 41.5
TARGET_LON = 15.5
LEADS = (1, 2, 3)


def _load_seas5_foggia_cell() -> pd.DataFrame:
    nc_files = sorted(RAW_DIR.glob("c3s_ecmwf_sys51_*.nc"))
    if len(nc_files) != 24:
        raise RuntimeError(f"Expected 24 ECMWF SEAS5.1 NetCDF files in {RAW_DIR}, found {len(nc_files)}")

    rows: list[dict] = []
    for nc_path in nc_files:
        with xr.open_dataset(nc_path) as ds:
            if "tprate" not in ds.data_vars or "t2m" not in ds.data_vars:
                raise KeyError(f"Missing tprate/t2m in {nc_path.name}: {list(ds.data_vars)}")
            tp_units = str(ds["tprate"].attrs.get("units", "")).strip()
            t2m_units = str(ds["t2m"].attrs.get("units", "")).strip()
            if "m s" not in tp_units and tp_units != "m/s":
                raise ValueError(f"Unexpected tprate units '{tp_units}' in {nc_path.name}")
            if t2m_units not in ("K", "kelvin"):
                raise ValueError(f"Unexpected t2m units '{t2m_units}' in {nc_path.name}")

            sub = ds[["tprate", "t2m"]].sel(
                latitude=TARGET_LAT,
                longitude=TARGET_LON,
                forecastMonth=list(LEADS),
            )
            init_times = pd.to_datetime(sub["forecast_reference_time"].values)
            leads = sub["forecastMonth"].values.astype(int)
            tp_arr = sub["tprate"].transpose("forecast_reference_time", "forecastMonth", "number").values
            t2m_arr = sub["t2m"].transpose("forecast_reference_time", "forecastMonth", "number").values

            for ti, init_ts in enumerate(init_times):
                row: dict = {
                    "init_date": init_ts.strftime("%Y-%m-01"),
                    "init_year": int(init_ts.year),
                    "init_month": int(init_ts.month),
                    "n_members": int(sub.sizes["number"]),
                }
                for li, lead in enumerate(leads):
                    valid_ts = init_ts + pd.DateOffset(months=int(lead) - 1)
                    n_days = monthrange(int(valid_ts.year), int(valid_ts.month))[1]

                    tp_members = np.clip(tp_arr[ti, li, :].astype(np.float64), 0.0, None) * 86400.0 * 1000.0 * n_days
                    t2m_members = t2m_arr[ti, li, :].astype(np.float64) - 273.15
                    if not (np.all(np.isfinite(tp_members)) and np.all(np.isfinite(t2m_members))):
                        raise ValueError(f"Non-finite values in {nc_path.name} init={init_ts} lead={lead}")

                    row[f"tp_mean_l{lead}_mm"] = float(np.mean(tp_members))
                    row[f"tp_std_l{lead}_mm"] = float(np.std(tp_members, ddof=1))
                    row[f"t2m_mean_l{lead}_c"] = float(np.mean(t2m_members))
                    row[f"t2m_std_l{lead}_c"] = float(np.std(t2m_members, ddof=1))
                rows.append(row)

    col_order = [
        "init_date", "init_year", "init_month", "n_members",
        "tp_mean_l1_mm", "tp_std_l1_mm", "t2m_mean_l1_c", "t2m_std_l1_c",
        "tp_mean_l2_mm", "tp_std_l2_mm", "t2m_mean_l2_c", "t2m_std_l2_c",
        "tp_mean_l3_mm", "tp_std_l3_mm", "t2m_mean_l3_c", "t2m_std_l3_c",
    ]
    df = pd.DataFrame(rows)[col_order].sort_values("init_date").reset_index(drop=True)
    return df


def _validate(df: pd.DataFrame) -> None:
    expected_dates = pd.date_range("1993-01-01", "2025-12-01", freq="MS").strftime("%Y-%m-%d").tolist()
    assert len(df) == 396, f"Expected 396 rows, got {len(df)}"
    assert df["init_date"].tolist() == expected_dates, "Missing or out-of-order init_date months"
    assert df.isna().sum().sum() == 0, "NaNs detected"
    num_cols = [c for c in df.columns if c != "init_date"]
    assert np.all(np.isfinite(df[num_cols].to_numpy(dtype=np.float64))), "Inf values detected"

    hind = df[df["init_year"] <= 2016]
    oper = df[df["init_year"] >= 2017]
    assert set(hind["n_members"].unique()) == {25}, f"Unexpected hindcast member count: {hind['n_members'].unique()}"
    assert set(oper["n_members"].unique()) == {51}, f"Unexpected operational member count: {oper['n_members'].unique()}"

    for lead in LEADS:
        assert (df[f"tp_mean_l{lead}_mm"] >= 0.0).all()
        assert (df[f"tp_std_l{lead}_mm"] >= 0.0).all()
        assert (df[f"t2m_std_l{lead}_c"] > 0.0).all()
        assert df[f"t2m_mean_l{lead}_c"].between(-10.0, 45.0).all()

        # Seasonal cycle check on valid calendar month
        valid_month = ((df["init_month"] - 1 + (lead - 1)) % 12) + 1
        clim_t = df.groupby(valid_month)[f"t2m_mean_l{lead}_c"].mean()
        warmest_m = int(clim_t.idxmax())
        coldest_m = int(clim_t.idxmin())
        assert warmest_m in (7, 8), f"Lead {lead} warmest month {warmest_m} not in Jul/Aug"
        assert coldest_m in (1, 2), f"Lead {lead} coldest month {coldest_m} not in Jan/Feb"
        print(f"Lead {lead} seasonal check OK: warmest_month={warmest_m} ({clim_t.loc[warmest_m]:.2f} C), "
              f"coldest_month={coldest_m} ({clim_t.loc[coldest_m]:.2f} C)")


def _diagnostic_vs_capitanata_era5(df: pd.DataFrame) -> None:
    if not ERA5_PATH.exists():
        print("ERA5 verification file not found; skipping bias/correlation summary.")
        return
    era = pd.read_parquet(ERA5_PATH)[["year", "month", "core_tp_mm", "core_t2m_c"]].copy()
    era["valid_date"] = pd.to_datetime(dict(year=era["year"], month=era["month"], day=1))

    # Monthly ERA5 climatology over 1993-2025 for anomaly correlation check
    era_93_25 = era[era["year"].between(1993, 2025)]
    obs_clim_tp = era_93_25.groupby("month")["core_tp_mm"].mean()
    obs_clim_t2 = era_93_25.groupby("month")["core_t2m_c"].mean()

    print("\n--- Diagnostic vs ERA5-Land Core Capitanata (1993-2025; for context only) ---")
    init_dt = pd.to_datetime(df["init_date"])
    for lead in LEADS:
        valid_dt = init_dt + pd.DateOffset(months=lead - 1)
        tmp = pd.DataFrame({
            "valid_date": valid_dt,
            "valid_month": valid_dt.dt.month,
            "fc_tp": df[f"tp_mean_l{lead}_mm"].values,
            "fc_t2m": df[f"t2m_mean_l{lead}_c"].values,
        }).merge(era, on="valid_date", how="inner")
        bias_tp = float((tmp["fc_tp"] - tmp["core_tp_mm"]).mean())
        bias_t2m = float((tmp["fc_t2m"] - tmp["core_t2m_c"]).mean())
        fc_tp_clim = tmp.groupby("valid_month")["fc_tp"].transform("mean")
        fc_t2_clim = tmp.groupby("valid_month")["fc_t2m"].transform("mean")
        acc_tp = float(np.corrcoef(tmp["fc_tp"] - fc_tp_clim, tmp["core_tp_mm"] - tmp["valid_month"].map(obs_clim_tp))[0, 1])
        acc_t2m = float(np.corrcoef(tmp["fc_t2m"] - fc_t2_clim, tmp["core_t2m_c"] - tmp["valid_month"].map(obs_clim_t2))[0, 1])
        raw_r_tp = float(np.corrcoef(tmp["fc_tp"], tmp["core_tp_mm"])[0, 1])
        raw_r_t2m = float(np.corrcoef(tmp["fc_t2m"], tmp["core_t2m_c"])[0, 1])
        print(
            f"Lead {lead}: tp bias={bias_tp:+.2f} mm/mo, raw_r={raw_r_tp:.3f}, anom_r={acc_tp:.3f} | "
            f"t2m bias={bias_t2m:+.2f} C, raw_r={raw_r_t2m:.3f}, anom_r={acc_t2m:.3f}"
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = _load_seas5_foggia_cell()
    _validate(df)
    _diagnostic_vs_capitanata_era5(df)

    csv_path = OUT_DIR / "capitanata_ecmwf_seas5_monthly_1993_2025.csv"
    pq_path = OUT_DIR / "capitanata_ecmwf_seas5_monthly_1993_2025.parquet"

    df_csv = df.copy()
    float_cols = [c for c in df_csv.columns if c not in ("init_date", "init_year", "init_month", "n_members")]
    df_csv[float_cols] = df_csv[float_cols].round(4)
    df_csv.to_csv(csv_path, index=False)
    df.to_parquet(pq_path, index=False, compression="zstd")

    print(f"\nWrote CSV:     {csv_path} ({csv_path.stat().st_size} bytes)")
    print(f"Wrote Parquet: {pq_path} ({pq_path.stat().st_size} bytes)")
    print("Shape:", df.shape)
    print(df.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
