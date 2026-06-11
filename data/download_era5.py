"""
Download ERA5 reanalysis data for 5 Bay of Bengal cyclones.

Run once from the project root:
    python data/download_era5.py

Requires ~/.cdsapirc with your Copernicus CDS credentials (see README or
the instructions printed when you run this script without the file).

Downloads for each cyclone:
  - 850 hPa u/v wind components (reanalysis-era5-pressure-levels)
  - Mean sea-level pressure      (reanalysis-era5-single-levels)
Merges both into  data/raw/<NAME>_era5.nc  (one file per cyclone).
"""

import sys
from pathlib import Path

# ── Cyclone download specs ────────────────────────────────────────────────────

CYCLONES = {
    "AMPHAN":  {"year": "2020", "month": "05", "day": "18", "time": "12:00", "lat": 20.15, "lon": 87.50},
    "FANI":    {"year": "2019", "month": "05", "day": "02", "time": "18:00", "lat": 19.50, "lon": 86.10},
    "NIVAR":   {"year": "2020", "month": "11", "day": "25", "time": "06:00", "lat": 11.70, "lon": 80.20},
    "PHAILIN": {"year": "2013", "month": "10", "day": "11", "time": "06:00", "lat": 19.10, "lon": 85.90},
    "GAJA":    {"year": "2018", "month": "11", "day": "15", "time": "00:00", "lat": 10.80, "lon": 79.80},
}

PAD_DEG = 5.0   # degrees padding around eye on each side (~555 km)

CDSAPIRC = Path.home() / ".cdsapirc"

CREDS_HELP = """
----------------------------------------------------------------------
  CDS API credentials not found at: {path}

  Steps to fix:
  1. Register (free) at https://cds.climate.copernicus.eu/
  2. Log in, click your name (top-right) -> "Your Profile"
  3. Scroll to "Personal Access Token" and copy the key
  4. Create the file  {path}  with this content:

       url: https://cds.climate.copernicus.eu/api
       key: <paste-your-token-here>

  5. Re-run this script.
----------------------------------------------------------------------
"""


def _check_credentials():
    if not CDSAPIRC.exists():
        print(CREDS_HELP.format(path=CDSAPIRC))
        sys.exit(1)


def _area(lat, lon):
    """Return [N, W, S, E] bounding box around eye."""
    return [lat + PAD_DEG, lon - PAD_DEG, lat - PAD_DEG, lon + PAD_DEG]


def download_cyclone(client, name, meta, out_dir: Path):
    import xarray as xr

    out_path = out_dir / f"{name}_era5.nc"
    if out_path.exists():
        print(f"[{name}] {out_path.name} already exists — skipping.")
        return

    area = _area(meta["lat"], meta["lon"])
    common = {
        "product_type": "reanalysis",
        "year":  meta["year"],
        "month": meta["month"],
        "day":   meta["day"],
        "time":  meta["time"],
        "area":  area,
        "data_format": "netcdf",
    }

    uv_tmp  = out_dir / f"_{name}_uv_tmp.nc"
    msl_tmp = out_dir / f"_{name}_msl_tmp.nc"

    print(f"\n[{name}] Downloading 850 hPa winds ({meta['year']}-{meta['month']}-{meta['day']} {meta['time']})...")
    client.retrieve(
        "reanalysis-era5-pressure-levels",
        {**common, "variable": ["u_component_of_wind", "v_component_of_wind"], "pressure_level": "850"},
        str(uv_tmp),
    )

    print(f"[{name}] Downloading mean sea-level pressure...")
    client.retrieve(
        "reanalysis-era5-single-levels",
        {**common, "variable": ["mean_sea_level_pressure"]},
        str(msl_tmp),
    )

    print(f"[{name}] Merging -> {out_path.name} ...")
    with xr.open_dataset(uv_tmp) as raw_uv, xr.open_dataset(msl_tmp) as raw_msl:
        ds_uv  = raw_uv.squeeze(drop=True).load()
        ds_msl = raw_msl.squeeze(drop=True).load()

        rename_uv = {}
        if "u10" in ds_uv:
            rename_uv["u10"] = "u"
        if "v10" in ds_uv:
            rename_uv["v10"] = "v"
        if rename_uv:
            ds_uv = ds_uv.rename(rename_uv)

        keep_uv  = [v for v in ["u", "v"] if v in ds_uv]
        keep_msl = [v for v in ["msl"]    if v in ds_msl]

        xr.merge([ds_uv[keep_uv], ds_msl[keep_msl]]).to_netcdf(out_path)

    uv_tmp.unlink(missing_ok=True)
    msl_tmp.unlink(missing_ok=True)

    size_mb = out_path.stat().st_size / 1e6
    print(f"[{name}] Saved {out_path.name}  ({size_mb:.1f} MB)")


def main():
    _check_credentials()

    try:
        import cdsapi
        import xarray  # noqa: F401
    except ImportError as e:
        print(f"Missing dependency: {e}\nRun: pip install cdsapi xarray netCDF4")
        sys.exit(1)

    out_dir = Path(__file__).parent / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)

    client = cdsapi.Client()

    for name, meta in CYCLONES.items():
        try:
            download_cyclone(client, name, meta, out_dir)
        except Exception as exc:
            print(f"[{name}] ERROR: {exc}")

    print("\nAll downloads complete. Files saved to data/raw/")
    print("You can now restart the server — it will use real ERA5 data automatically.")


if __name__ == "__main__":
    main()
