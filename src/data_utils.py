"""
Data utilities: ERA5 loading, IBTrACS parsing, normalisation, and synthetic
Rankine-vortex data generation for demo / offline use.
"""

import numpy as np
import pandas as pd
import torch
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, Optional, Union

# ── Cyclone catalogue ─────────────────────────────────────────────────────────

CYCLONES = {
    "AMPHAN": {
        "year": 2020,
        "peak_time": "2020-05-18 12:00",
        "true_lat": 20.15,
        "true_lon": 87.50,
        "max_wind_ms": 72.0,   # m/s
        "min_pressure_hpa": 920.0,
        "intensity": "Super Cyclonic Storm",
        "intensity_badge": "super",
        "peak_wind_kmh": 259,
    },
    "FANI": {
        "year": 2019,
        "peak_time": "2019-05-02 18:00",
        "true_lat": 19.50,
        "true_lon": 86.10,
        "max_wind_ms": 69.0,
        "min_pressure_hpa": 932.0,
        "intensity": "Extremely Severe Cyclonic Storm",
        "intensity_badge": "extreme",
        "peak_wind_kmh": 250,
    },
    "NIVAR": {
        "year": 2020,
        "peak_time": "2020-11-25 06:00",
        "true_lat": 11.70,
        "true_lon": 80.20,
        "max_wind_ms": 33.0,
        "min_pressure_hpa": 977.0,
        "intensity": "Very Severe Cyclonic Storm",
        "intensity_badge": "severe",
        "peak_wind_kmh": 120,
    },
    "PHAILIN": {
        "year": 2013,
        "peak_time": "2013-10-11 06:00",
        "true_lat": 19.10,
        "true_lon": 85.90,
        "max_wind_ms": 61.0,
        "min_pressure_hpa": 940.0,
        "intensity": "Very Severe Cyclonic Storm",
        "intensity_badge": "severe",
        "peak_wind_kmh": 220,
    },
    "GAJA": {
        "year": 2018,
        "peak_time": "2018-11-15 00:00",
        "true_lat": 10.80,
        "true_lon": 79.80,
        "max_wind_ms": 33.0,
        "min_pressure_hpa": 984.0,
        "intensity": "Severe Cyclonic Storm",
        "intensity_badge": "moderate",
        "peak_wind_kmh": 120,
    },
}

DOMAIN_KM = 500.0   # square domain half-width in km
DOMAIN_M  = DOMAIN_KM * 1e3


# ── Normalisation helpers ──────────────────────────────────────────────────────

@dataclass
class Normaliser:
    lat_centre: float
    lon_centre: float
    domain_km: float
    u_max: float     # m/s
    p_centre: float  # hPa (ambient)
    p_min: float     # hPa (eye)

    @property
    def u_scale(self):
        return self.u_max

    @property
    def p_scale(self):
        return (self.p_centre - self.p_min) * 100.0   # Pa

    def xy_to_norm(self, lat: np.ndarray, lon: np.ndarray):
        km_per_deg_lat = 111.0
        km_per_deg_lon = 111.0 * np.cos(np.radians(self.lat_centre))
        half = self.domain_km / 2.0
        x_norm = (lon - self.lon_centre) * km_per_deg_lon / half
        y_norm = (lat - self.lat_centre) * km_per_deg_lat / half
        return x_norm, y_norm

    def norm_to_xy(self, x_norm: float, y_norm: float):
        km_per_deg_lat = 111.0
        km_per_deg_lon = 111.0 * np.cos(np.radians(self.lat_centre))
        half = self.domain_km / 2.0
        lon = self.lon_centre + x_norm * half / km_per_deg_lon
        lat = self.lat_centre + y_norm * half / km_per_deg_lat
        return lat, lon

    def wind_to_norm(self, u: np.ndarray, v: np.ndarray):
        return u / self.u_scale, v / self.u_scale

    def pressure_to_norm(self, p_hpa: np.ndarray):
        return (p_hpa - self.p_min) / (self.p_centre - self.p_min)


# ── Synthetic Rankine-vortex data (offline demo) ───────────────────────────────

def rankine_vortex(
    lats: np.ndarray,
    lons: np.ndarray,
    eye_lat: float,
    eye_lon: float,
    vmax: float,
    rmax_km: float = 50.0,
    p_env_hpa: float = 1010.0,
    rho: float = 1.225,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Rankine vortex wind and pressure model.
    Returns (u, v) in m/s and pressure in hPa.
    """
    km_per_deg_lat = 111.0
    km_per_deg_lon = 111.0 * np.cos(np.radians(eye_lat))
    dx_km = (lons - eye_lon) * km_per_deg_lon
    dy_km = (lats - eye_lat) * km_per_deg_lat
    r_km = np.sqrt(dx_km**2 + dy_km**2)
    r_km = np.maximum(r_km, 1.0)   # avoid divide-by-zero at eye

    # Tangential wind speed
    v_tan = np.where(
        r_km <= rmax_km,
        vmax * r_km / rmax_km,
        vmax * rmax_km / r_km,
    )

    # Direction: cyclonic (anticlockwise in NH, f > 0)
    theta = np.arctan2(dy_km, dx_km)
    u = -v_tan * np.sin(theta)
    v =  v_tan * np.cos(theta)

    # Pressure: Holland (1980) simplified
    r_m = r_km * 1e3
    rmax_m = rmax_km * 1e3
    dp_hpa = (p_env_hpa - (p_env_hpa - 30.0)) * np.exp(-(rmax_m / (r_m + 1e-3))**0.8)
    pressure = p_env_hpa - dp_hpa

    return u, v, pressure


def generate_synthetic_observations(
    cyclone_name: str,
    n_obs: int = 20,
    noise_ms: float = 2.0,
    seed: Optional[int] = None,
) -> dict:
    """
    Generate sparse synthetic satellite-like wind observations for a cyclone
    using a Rankine vortex. Used for demo and testing without real data.
    """
    if seed is not None:
        np.random.seed(seed)

    meta = CYCLONES[cyclone_name]
    eye_lat = meta["true_lat"]
    eye_lon = meta["true_lon"]
    vmax = meta["max_wind_ms"]
    p_env = 1010.0
    p_min = meta["min_pressure_hpa"]

    norm = Normaliser(
        lat_centre=eye_lat,
        lon_centre=eye_lon,
        domain_km=DOMAIN_KM,
        u_max=vmax,
        p_centre=p_env,
        p_min=p_min,
    )

    # Random observation locations within the domain
    half_deg_lat = DOMAIN_KM / 2.0 / 111.0
    half_deg_lon = DOMAIN_KM / 2.0 / (111.0 * np.cos(np.radians(eye_lat)))
    obs_lat = eye_lat + (np.random.rand(n_obs) * 2 - 1) * half_deg_lat
    obs_lon = eye_lon + (np.random.rand(n_obs) * 2 - 1) * half_deg_lon

    u_true, v_true, p_true = rankine_vortex(
        obs_lat, obs_lon, eye_lat, eye_lon, vmax,
        p_env_hpa=p_env,
    )

    # Add Gaussian noise
    u_obs = u_true + np.random.randn(n_obs) * noise_ms
    v_obs = v_true + np.random.randn(n_obs) * noise_ms

    x_norm, y_norm = norm.xy_to_norm(obs_lat, obs_lon)
    u_norm, v_norm = norm.wind_to_norm(u_obs, v_obs)
    p_norm = norm.pressure_to_norm(p_true)

    # Validation: full wind grid (for visualisation)
    grid_size = 40
    lat_grid = np.linspace(eye_lat - half_deg_lat, eye_lat + half_deg_lat, grid_size)
    lon_grid = np.linspace(eye_lon - half_deg_lon, eye_lon + half_deg_lon, grid_size)
    lon_g, lat_g = np.meshgrid(lon_grid, lat_grid)
    u_g, v_g, p_g = rankine_vortex(lat_g, lon_g, eye_lat, eye_lon, vmax, p_env_hpa=p_env)

    return {
        "cyclone": cyclone_name,
        "meta": meta,
        "norm": norm,
        # Observation tensors (normalised)
        "x_obs": torch.tensor(x_norm, dtype=torch.float32),
        "y_obs": torch.tensor(y_norm, dtype=torch.float32),
        "u_obs": torch.tensor(u_norm, dtype=torch.float32),
        "v_obs": torch.tensor(v_norm, dtype=torch.float32),
        "p_obs": torch.tensor(p_norm, dtype=torch.float32),
        # Physical-unit obs
        "obs_lat": obs_lat,
        "obs_lon": obs_lon,
        "u_obs_ms": u_obs,
        "v_obs_ms": v_obs,
        # Ground-truth grid for evaluation
        "grid_lat": lat_g,
        "grid_lon": lon_g,
        "grid_u": u_g,
        "grid_v": v_g,
        "grid_p": p_g,
    }


# ── IBTrACS loader ─────────────────────────────────────────────────────────────

def load_ibtracks(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Parse IBTrACS NI CSV and return relevant columns for our cyclones."""
    df = pd.read_csv(csv_path, skiprows=[1], low_memory=False)
    df = df[df["NAME"].str.strip().isin(CYCLONES.keys())]
    df = df[["ISO_TIME", "NAME", "LAT", "LON", "WMO_WIND", "WMO_PRES"]].copy()
    df["LAT"] = pd.to_numeric(df["LAT"], errors="coerce")
    df["LON"] = pd.to_numeric(df["LON"], errors="coerce")
    df["ISO_TIME"] = pd.to_datetime(df["ISO_TIME"], errors="coerce")
    return df.dropna(subset=["LAT", "LON"])


def get_peak_row(df: pd.DataFrame, name: str) -> pd.Series:
    """Return the IBTrACS row at peak intensity for a named cyclone."""
    sub = df[df["NAME"].str.strip() == name].copy()
    sub["WMO_WIND"] = pd.to_numeric(sub["WMO_WIND"], errors="coerce")
    return sub.loc[sub["WMO_WIND"].idxmax()]


# ── ERA5 loader (requires xarray + netCDF4) ────────────────────────────────────

def load_era5_obs(nc_path: Union[str, Path], cyclone_name: str, n_obs: int = 20) -> dict:
    """
    Load ERA5 NetCDF, subsample to n_obs points, return normalised tensors.
    Falls back to synthetic data if xarray is not available.
    """
    try:
        import xarray as xr
    except ImportError:
        print("xarray not installed — falling back to synthetic data.")
        return generate_synthetic_observations(cyclone_name, n_obs)

    meta = CYCLONES[cyclone_name]
    ds = xr.open_dataset(nc_path)
    u_field = ds["u"].values.squeeze()
    v_field = ds["v"].values.squeeze()
    p_field = ds["msl"].values.squeeze() / 100.0   # Pa → hPa
    lats = ds["latitude"].values
    lons = ds["longitude"].values

    lon_g, lat_g = np.meshgrid(lons, lats)
    idx = np.random.choice(u_field.size, n_obs, replace=False)
    obs_lat = lat_g.ravel()[idx]
    obs_lon = lon_g.ravel()[idx]
    u_obs   = u_field.ravel()[idx]
    v_obs   = v_field.ravel()[idx]

    norm = Normaliser(
        lat_centre=meta["true_lat"],
        lon_centre=meta["true_lon"],
        domain_km=DOMAIN_KM,
        u_max=meta["max_wind_ms"],
        p_centre=1010.0,
        p_min=meta["min_pressure_hpa"],
    )
    x_norm, y_norm = norm.xy_to_norm(obs_lat, obs_lon)
    u_norm, v_norm = norm.wind_to_norm(u_obs, v_obs)
    p_norm = norm.pressure_to_norm(p_field.ravel()[idx])

    return {
        "cyclone": cyclone_name,
        "meta": meta,
        "norm": norm,
        "x_obs": torch.tensor(x_norm, dtype=torch.float32),
        "y_obs": torch.tensor(y_norm, dtype=torch.float32),
        "u_obs": torch.tensor(u_norm, dtype=torch.float32),
        "v_obs": torch.tensor(v_norm, dtype=torch.float32),
        "p_obs": torch.tensor(p_norm, dtype=torch.float32),
        "obs_lat": obs_lat,
        "obs_lon": obs_lon,
    }
