from pathlib import Path
import time
import ee
import numpy as np
import xarray as xr
from xee import helpers

ee.Initialize(project="era-land5",
              opt_url="https://earthengine-highvolume.googleapis.com")

BANDS = [
    # già usate nel notebook 1
    "temperature_2m", "temperature_2m_min", "temperature_2m_max", "skin_temperature",
    *[f"soil_temperature_level_{i}" for i in range(1, 5)],
    *[f"volumetric_soil_water_layer_{i}" for i in range(1, 5)],
    "total_precipitation_sum", "total_evaporation_sum", "potential_evaporation_sum",
    # nuove
    "surface_pressure", "u_component_of_wind_10m", "v_component_of_wind_10m",
    "dewpoint_temperature_2m", "surface_solar_radiation_downwards_sum",
]

# centri delle celle su multipli di 0.1°, come la griglia ERA5-Land (41.5, 15.5, ...)
STEP = 0.1
LON_MIN, LON_MAX = 13.5, 16.5
LAT_MIN, LAT_MAX = 40.5, 42.5
grid = {
    "crs": "EPSG:4326",
    "crs_transform": (STEP, 0, LON_MIN - STEP / 2, 0, -STEP, LAT_MAX + STEP / 2),
    "shape_2d": (round((LON_MAX - LON_MIN) / STEP) + 1,   # larghezza: 31
                 round((LAT_MAX - LAT_MIN) / STEP) + 1),  # altezza: 21
}

OUT = Path(__file__).resolve().parents[2] / "data" / "raw" / "gee_daily"  # radice del repo
OUT.mkdir(parents=True, exist_ok=True)

collection = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR").select(BANDS)
print("griglia nativa:", helpers.extract_grid_params(collection)["crs_transform"])

# ultimo giorno disponibile su Earth Engine (latenza di circa 3 mesi)
last_day = (ee.Date(collection.filterDate("2025-01-01", "2100-01-01")
                    .aggregate_max("system:time_start"))
            .format("YYYY-MM-dd").getInfo())
print("ultimo giorno disponibile:", last_day)
FIRST_YEAR, LAST_YEAR = 1990, int(last_day[:4])


def is_complete(path, year):
    """True se il file esiste e arriva al 31 dicembre; l'anno in corso viene riscaricato."""
    if not path.exists():
        return False
    with xr.open_dataset(path) as old:
        return old.time.values[-1] >= np.datetime64(f"{year}-12-31")


for year in range(FIRST_YEAR, LAST_YEAR + 1):   # primo giro di prova: range(1990, 1991)
    path = OUT / f"era5land_daily_{year}.nc"
    if is_complete(path, year):
        continue
    start = time.time()
    ds = xr.open_dataset(collection.filterDate(f"{year}-01-01", f"{year + 1}-01-01"),
                         engine="ee", **grid)
    ds = ds.rename({"x": "longitude", "y": "latitude"})
    ds = ds.assign_coords(latitude=ds.latitude.round(2), longitude=ds.longitude.round(2))
    ds.load().astype("float32").to_netcdf(path)
    print(f"{year}: {dict(ds.sizes)} in {time.time() - start:.0f} s")