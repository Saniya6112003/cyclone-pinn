"""
Evaluation metrics:
  - Eye position error (haversine km)
  - Wind field RMSE
  - PDE residual map (physics violation)
  - Summary table across all cyclones
"""

import torch
import numpy as np
import json
from pathlib import Path
from typing import Dict, List

from src.train import haversine_km
from src.physics import compute_pde_residuals, sample_collocation_points
from src.data_utils import DOMAIN_M, generate_synthetic_observations, CYCLONES


def evaluate_wind_field(model, cyclone_data: dict, grid_size: int = 40) -> Dict:
    """
    Predict wind and pressure on a regular grid and compute RMSE vs ground truth.
    Returns dict with grid arrays for visualisation.
    """
    model.eval()
    norm = cyclone_data["norm"]
    meta = cyclone_data["meta"]

    lat_c = meta["true_lat"]
    lon_c = meta["true_lon"]
    half_deg_lat = 500 / 2 / 111.0
    half_deg_lon = 500 / 2 / (111.0 * np.cos(np.radians(lat_c)))

    lats = np.linspace(lat_c - half_deg_lat, lat_c + half_deg_lat, grid_size)
    lons = np.linspace(lon_c - half_deg_lon, lon_c + half_deg_lon, grid_size)
    lon_g, lat_g = np.meshgrid(lons, lats)

    x_norm, y_norm = norm.xy_to_norm(lat_g.ravel(), lon_g.ravel())
    x_t = torch.tensor(x_norm, dtype=torch.float32)
    y_t = torch.tensor(y_norm, dtype=torch.float32)

    with torch.no_grad():
        u_n, v_n, p_n = model(x_t, y_t)

    u_pred = u_n.numpy() * norm.u_scale
    v_pred = v_n.numpy() * norm.u_scale
    p_pred = p_n.numpy() * (norm.p_centre - norm.p_min) + norm.p_min

    result = {
        "lat_grid": lat_g.tolist(),
        "lon_grid": lon_g.tolist(),
        "u_pred":   u_pred.reshape(grid_size, grid_size).tolist(),
        "v_pred":   v_pred.reshape(grid_size, grid_size).tolist(),
        "p_pred":   p_pred.reshape(grid_size, grid_size).tolist(),
        "wind_speed": np.sqrt(u_pred**2 + v_pred**2).reshape(grid_size, grid_size).tolist(),
    }

    if "grid_u" in cyclone_data:
        gt_u = cyclone_data["grid_u"].ravel()
        gt_v = cyclone_data["grid_v"].ravel()
        wind_rmse = float(np.sqrt(((u_pred - gt_u)**2 + (v_pred - gt_v)**2).mean()))
        result["wind_rmse_ms"] = wind_rmse

    return result


def evaluate_pde_residuals(
    model,
    cyclone_data: dict,
    n_points: int = 1000,
    device: str = "cpu",
) -> Dict:
    """
    Compute PDE residual magnitude across the domain.
    Returns scalar summary and per-point values for the physics violation map.
    """
    model.eval()
    norm = cyclone_data["norm"]
    meta = cyclone_data["meta"]

    x_col, y_col = sample_collocation_points(n_points, device=device)

    with torch.enable_grad():
        r_cont, r_mom_x, r_mom_y = compute_pde_residuals(
            model, x_col, y_col,
            meta["true_lat"], norm.u_scale, norm.p_scale, DOMAIN_M
        )

    r_cont  = r_cont.detach().numpy()
    r_mom_x = r_mom_x.detach().numpy()
    r_mom_y = r_mom_y.detach().numpy()

    total_residual = np.sqrt(r_cont**2 + r_mom_x**2 + r_mom_y**2)

    pct_violating = float((total_residual > 1e-3).mean() * 100)

    return {
        "mean_continuity_residual": float(np.abs(r_cont).mean()),
        "mean_momentum_residual":   float(np.sqrt(r_mom_x**2 + r_mom_y**2).mean()),
        "pct_physics_violations":   pct_violating,
        "x_col":       x_col.numpy().tolist(),
        "y_col":       y_col.numpy().tolist(),
        "residual_mag": total_residual.tolist(),
    }


def full_evaluation(model, cyclone_data: dict, device: str = "cpu") -> Dict:
    """Run all metrics for one cyclone and return a JSON-serialisable dict."""
    meta = cyclone_data["meta"]
    pred_lat, pred_lon = model.denormalise_eye(meta["true_lat"], meta["true_lon"])
    error_km = haversine_km(pred_lat, pred_lon, meta["true_lat"], meta["true_lon"])

    wind = evaluate_wind_field(model, cyclone_data)
    pde  = evaluate_pde_residuals(model, cyclone_data, device=device)

    return {
        "cyclone":           cyclone_data["cyclone"],
        "pred_eye_lat":      pred_lat,
        "pred_eye_lon":      pred_lon,
        "true_eye_lat":      meta["true_lat"],
        "true_eye_lon":      meta["true_lon"],
        "eye_error_km":      error_km,
        "wind_rmse_ms":      wind.get("wind_rmse_ms"),
        "pct_pde_violation": pde["pct_physics_violations"],
        "wind_field":        wind,
        "pde_map":           pde,
    }


def run_all_cyclones(
    checkpoint_dir: str = "data/processed",
    output_json: str = "data/processed/results.json",
    device: str = "cpu",
    use_synthetic: bool = True,
) -> List[Dict]:
    """
    Load trained models for all 5 cyclones, evaluate, and write results.json.
    Set use_synthetic=True to generate demo results without real data.
    """
    results = []
    for name in CYCLONES:
        ckpt = Path(checkpoint_dir) / f"{name}_pinn.pt"
        if not ckpt.exists():
            print(f"No checkpoint for {name} — skipping.")
            continue

        from src.model import CyclonePINN
        model = CyclonePINN().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.eval()

        data = generate_synthetic_observations(name, seed=42)
        res  = full_evaluation(model, data, device)
        results.append(res)
        print(f"{name}: eye error = {res['eye_error_km']:.1f} km")

    if results:
        with open(output_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results written to {output_json}")

    return results


def print_summary_table(results: List[Dict]):
    print(f"\n{'Cyclone':<12} {'Pred (lat,lon)':<22} {'True (lat,lon)':<22} {'Error (km)':<12} {'PDE viol%'}")
    print("-" * 80)
    errors = []
    for r in results:
        print(
            f"{r['cyclone']:<12} "
            f"({r['pred_eye_lat']:.2f},{r['pred_eye_lon']:.2f})     "
            f"({r['true_eye_lat']:.2f},{r['true_eye_lon']:.2f})     "
            f"{r['eye_error_km']:.1f} km        "
            f"{r['pct_pde_violation']:.1f}%"
        )
        errors.append(r["eye_error_km"])
    if errors:
        print(f"\nMean eye error: {np.mean(errors):.1f} km")
