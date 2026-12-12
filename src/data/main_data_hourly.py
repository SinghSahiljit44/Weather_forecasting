from pathlib import Path
import time
import ee
import numpy as np
import pandas as pd
import xarray as xr
from xee import helpers

ee.Initialize(project="era-land5",
              opt_url="https://earthengine-highvolume.googleapis.com")

# ~0.85 GB per banda (651 celle x ~323.000 ore, float32): tutte e 18 fanno ~15 GB.
# Per risparmiare spazio e tempo commentate quelle che non servono.
BANDS = [
    # pioggia ed evaporazione: valore orario già de-accumulato, ora che termina al timestamp
    "total_precipitation_hourly", "total_evaporation_hourly", "potential_evaporation_hourly",
    # dinamiche
    "surface_pressure", "u_component_of_wind_10m", "v_component_of_wind_10m",
    "dewpoint_temperature_2m", "surface_solar_radiation_downwards_hourly",
    # temperatura
    "temperature_2m", "skin_temperature",
    # suolo: varia lentamente, il giornaliero di solito basta
    *[f"soil_temperature_level_{i}" for i in range(1, 5)],
    *[f"volumetric_soil_water_layer_{i}" for i in range(1, 5)],
]

# stessa griglia del giornaliero: centri delle celle su multipli di 0.1°
STEP = 0.1
LON_MIN, LON_MAX = 13.5, 16.5
LAT_MIN, LAT_MAX = 40.5, 42.5
grid = {
    "crs": "EPSG:4326",
    "crs_transform": (STEP, 0, LON_MIN - STEP / 2, 0, -STEP, LAT_MAX + STEP / 2),
    "shape_2d": (round((LON_MAX - LON_MIN) / STEP) + 1,   # larghezza: 31
                 round((LAT_MAX - LAT_MIN) / STEP) + 1),  # altezza: 21
}

OUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "gee_hourly"  # radice del repo
OUT.mkdir(parents=True, exist_ok=True)

collection = ee.ImageCollection("ECMWF/ERA5_LAND/HOURLY").select(BANDS)
print("griglia nativa:", helpers.extract_grid_params(collection)["crs_transform"])

# ultima ora disponibile su Earth Engine (latenza di circa 3 mesi)
last_hour = pd.Timestamp(
    ee.Date(collection.filterDate("2026-01-01", "2100-01-01")
            .aggregate_max("system:time_start"))
    .format("YYYY-MM-dd'T'HH:mm").getInfo()
)
print("ultima ora disponibile:", last_hour)
MONTHS = pd.date_range("1990-01-01", last_hour, freq="MS")   # primo giro di prova: MONTHS[:1]


def is_complete(path, month_end):
    """True se il file esiste e arriva all'ultima ora del mese; il mese in corso viene riscaricato."""
    if not path.exists():
        return False
    with xr.open_dataset(path) as old:
        return old.time.values[-1] >= np.datetime64(month_end - pd.Timedelta(hours=1))


for month in MONTHS:
    month_end = month + pd.offsets.MonthBegin(1)
    path = OUT / f"era5land_hourly_{month:%Y_%m}.nc"
    if is_complete(path, month_end):
        continue
    start = time.time()
    ds = xr.open_dataset(collection.filterDate(f"{month:%Y-%m-%d}", f"{month_end:%Y-%m-%d}"),
                         engine="ee", **grid)
    ds = ds.rename({"x": "longitude", "y": "latitude"})
    ds = ds.assign_coords(latitude=ds.latitude.round(2), longitude=ds.longitude.round(2))
    ds.load().astype("float32").to_netcdf(path)
    print(f"{month:%Y-%m}: {dict(ds.sizes)} in {time.time() - start:.0f} s")
