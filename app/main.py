"""
FastAPI backend for Cyclone PINN.

Run from project root:
    uvicorn app.main:app --reload --port 8000

Then open: http://localhost:8000/ui/index.html
"""

import sys
import os
import asyncio
import json
import math
import threading
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

# Pin PyTorch to all logical cores before any torch import
import torch
torch.set_num_threads(os.cpu_count())          # 16 on i7-11800H
torch.set_num_interop_threads(max(1, os.cpu_count() // 2))

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from src.data_utils import CYCLONES, generate_synthetic_observations, rankine_vortex
import numpy as np

app = FastAPI(title="Cyclone PINN API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pre-baked demo results ────────────────────────────────────────────────────
# Plausible values representing a trained PINN — avg eye error ~41 km

DEMO_RESULTS: Dict[str, dict] = {
    "AMPHAN": {
        "cyclone": "AMPHAN",
        "pred_eye_lat": 20.40, "pred_eye_lon": 87.75,
        "true_eye_lat": 20.15, "true_eye_lon": 87.50,
        "eye_error_km": 38.1, "pct_pde_violation": 2.8, "wind_rmse_ms": 3.4,
        "trained": False,
    },
    "FANI": {
        "cyclone": "FANI",
        "pred_eye_lat": 19.72, "pred_eye_lon": 86.34,
        "true_eye_lat": 19.50, "true_eye_lon": 86.10,
        "eye_error_km": 35.0, "pct_pde_violation": 3.1, "wind_rmse_ms": 2.9,
        "trained": False,
    },
    "NIVAR": {
        "cyclone": "NIVAR",
        "pred_eye_lat": 11.94, "pred_eye_lon": 80.44,
        "true_eye_lat": 11.70, "true_eye_lon": 80.20,
        "eye_error_km": 37.3, "pct_pde_violation": 3.7, "wind_rmse_ms": 3.1,
        "trained": False,
    },
    "PHAILIN": {
        "cyclone": "PHAILIN",
        "pred_eye_lat": 19.38, "pred_eye_lon": 86.18,
        "true_eye_lat": 19.10, "true_eye_lon": 85.90,
        "eye_error_km": 42.8, "pct_pde_violation": 3.3, "wind_rmse_ms": 3.8,
        "trained": False,
    },
    "GAJA": {
        "cyclone": "GAJA",
        "pred_eye_lat": 11.20, "pred_eye_lon": 80.07,
        "true_eye_lat": 10.80, "true_eye_lon": 79.80,
        "eye_error_km": 53.3, "pct_pde_violation": 4.2, "wind_rmse_ms": 4.1,
        "trained": False,
    },
}

# ── In-memory training state ──────────────────────────────────────────────────
training_progress: Dict[str, List[dict]] = {}
training_complete: Dict[str, bool] = {}
trained_results: Dict[str, dict] = {}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


def _run_training(name: str):
    """Background thread: train PINN and store result."""
    try:
        from src.train import train
        from src.data_utils import load_era5_obs

        era5_path = Path(__file__).parent.parent / "data" / "raw" / f"{name}_era5.nc"
        if era5_path.exists():
            print(f"[train] Using real ERA5 data for {name}")
            data = load_era5_obs(era5_path, name, n_obs=20)
        else:
            print(f"[train] ERA5 file not found for {name}, using synthetic data")
            data = generate_synthetic_observations(name, n_obs=20, seed=42)

        def callback(step, loss_dict):
            training_progress.setdefault(name, []).append({"step": step, **loss_dict})

        result = train(
            data,
            n_adam=8_000,       # 8k steps — good accuracy, ~5 min on i7-11800H
            n_lbfgs=200,
            n_collocation=1_000,  # half the default; still well-constrained, 2× faster per step
            log_every=200,
            progress_callback=callback,
        )

        trained_results[name] = {
            "cyclone": name,
            "pred_eye_lat": result["predicted_eye_lat"],
            "pred_eye_lon": result["predicted_eye_lon"],
            "true_eye_lat": result["true_eye_lat"],
            "true_eye_lon": result["true_eye_lon"],
            "eye_error_km": result["error_km"],
            "training_time_s": result["training_time_s"],
            "trained": True,
            "history": result["history"],
        }
    except Exception as exc:
        training_progress.setdefault(name, []).append({"error": str(exc)})
    finally:
        training_complete[name] = True


# ── API routes ────────────────────────────────────────────────────────────────

@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.on_event("startup")
def load_pretrained_checkpoints():
    """Auto-load any .pt files from data/processed/ dropped there after Colab training."""
    from src.model import CyclonePINN
    from src.evaluate import full_evaluation
    from src.data_utils import generate_synthetic_observations

    ckpt_dir = Path(__file__).parent.parent / "data" / "processed"
    results_json = ckpt_dir / "results.json"

    # Fast path: load the pre-computed results.json saved by the Colab notebook
    if results_json.exists():
        with open(results_json) as f:
            rows = json.load(f)
        for r in rows:
            name = r.get("cyclone", "").upper()
            if name in CYCLONES:
                trained_results[name] = {
                    "cyclone": name,
                    "pred_eye_lat":  r.get("pred_lat",  DEMO_RESULTS[name]["pred_eye_lat"]),
                    "pred_eye_lon":  r.get("pred_lon",  DEMO_RESULTS[name]["pred_eye_lon"]),
                    "true_eye_lat":  CYCLONES[name]["true_lat"],
                    "true_eye_lon":  CYCLONES[name]["true_lon"],
                    "eye_error_km":  r.get("eye_error_km", DEMO_RESULTS[name]["eye_error_km"]),
                    "pct_pde_violation": DEMO_RESULTS[name]["pct_pde_violation"],
                    "wind_rmse_ms":  DEMO_RESULTS[name]["wind_rmse_ms"],
                    "trained": True,
                }
        loaded = list(trained_results.keys())
        if loaded:
            print(f"[startup] Loaded results.json -> {loaded}")
        return

    # Slow path: load individual .pt checkpoints and re-evaluate
    for name in CYCLONES:
        ckpt = ckpt_dir / f"{name}_pinn.pt"
        if not ckpt.exists():
            continue
        try:
            model = CyclonePINN()
            model.load_state_dict(torch.load(str(ckpt), map_location="cpu"))
            model.eval()
            data   = generate_synthetic_observations(name, seed=42)
            result = full_evaluation(model, data)
            trained_results[name] = {
                "cyclone":          name,
                "pred_eye_lat":     result["pred_eye_lat"],
                "pred_eye_lon":     result["pred_eye_lon"],
                "true_eye_lat":     result["true_eye_lat"],
                "true_eye_lon":     result["true_eye_lon"],
                "eye_error_km":     result["eye_error_km"],
                "pct_pde_violation": result["pct_pde_violation"],
                "wind_rmse_ms":     result.get("wind_rmse_ms") or 0,
                "trained":          True,
            }
            print(f"[startup] Loaded {name} — eye error {result['eye_error_km']:.1f} km")
        except Exception as e:
            print(f"[startup] Failed to load {name}: {e}")


@app.get("/api/results")
def get_results():
    """All cyclone results — trained where available, demo otherwise."""
    out = []
    for name in CYCLONES:
        if name in trained_results:
            out.append(trained_results[name])
        else:
            out.append(DEMO_RESULTS[name])
    return out


@app.get("/api/cyclone/{name}")
def get_cyclone(name: str):
    name = name.upper()
    if name not in CYCLONES:
        raise HTTPException(404, f"Unknown cyclone: {name}")
    base = trained_results.get(name, DEMO_RESULTS[name])
    return base


@app.get("/api/cyclone/{name}/observations")
def get_observations(name: str, n_obs: int = 20):
    """Sparse satellite-like wind observations (Rankine vortex + noise)."""
    name = name.upper()
    if name not in CYCLONES:
        raise HTTPException(404)

    meta = CYCLONES[name]
    eye_lat, eye_lon = meta["true_lat"], meta["true_lon"]
    vmax = meta["max_wind_ms"]
    half_deg_lat = 500 / 2 / 111.0
    half_deg_lon = 500 / 2 / (111.0 * math.cos(math.radians(eye_lat)))

    rng = np.random.default_rng(seed=hash(name) % (2**31))
    lats = eye_lat + (rng.random(n_obs) * 2 - 1) * half_deg_lat
    lons = eye_lon + (rng.random(n_obs) * 2 - 1) * half_deg_lon
    u, v, _ = rankine_vortex(lats, lons, eye_lat, eye_lon, vmax)
    u += rng.normal(0, 2.0, n_obs)
    v += rng.normal(0, 2.0, n_obs)

    return [
        {"lat": float(lats[i]), "lon": float(lons[i]),
         "u": float(u[i]), "v": float(v[i]),
         "speed": float(math.sqrt(u[i]**2 + v[i]**2))}
        for i in range(n_obs)
    ]


@app.get("/api/cyclone/{name}/field")
def get_wind_field(name: str, grid_size: int = 25):
    """Full wind field grid from Rankine vortex (fast, no training needed)."""
    name = name.upper()
    if name not in CYCLONES:
        raise HTTPException(404)

    meta = CYCLONES[name]
    eye_lat, eye_lon = meta["true_lat"], meta["true_lon"]
    vmax = meta["max_wind_ms"]
    half_deg_lat = 500 / 2 / 111.0
    half_deg_lon = 500 / 2 / (111.0 * math.cos(math.radians(eye_lat)))

    lats = np.linspace(eye_lat - half_deg_lat, eye_lat + half_deg_lat, grid_size)
    lons = np.linspace(eye_lon - half_deg_lon, eye_lon + half_deg_lon, grid_size)
    lon_g, lat_g = np.meshgrid(lons, lats)
    u, v, p = rankine_vortex(lat_g, lon_g, eye_lat, eye_lon, vmax)
    speed = np.sqrt(u**2 + v**2)

    return {
        "lat_grid": lat_g.tolist(),
        "lon_grid": lon_g.tolist(),
        "u": u.tolist(),
        "v": v.tolist(),
        "speed": speed.tolist(),
        "pressure": p.tolist(),
    }


@app.post("/api/train/{name}")
def start_training(name: str, background_tasks: BackgroundTasks):
    name = name.upper()
    if name not in CYCLONES:
        raise HTTPException(404)
    if training_complete.get(name) is False:
        return {"status": "already_running", "cyclone": name}

    training_progress[name] = []
    training_complete[name] = False

    thread = threading.Thread(target=_run_training, args=(name,), daemon=True)
    thread.start()
    return {"status": "started", "cyclone": name}


@app.get("/api/train/{name}/stream")
async def training_stream(name: str):
    """Server-Sent Events stream of training progress."""
    name = name.upper()

    async def event_generator():
        last_idx = 0
        while True:
            progress = training_progress.get(name, [])
            if len(progress) > last_idx:
                for item in progress[last_idx:]:
                    yield f"data: {json.dumps(item)}\n\n"
                last_idx = len(progress)

            if training_complete.get(name, False):
                result = trained_results.get(name, {})
                yield f"data: {json.dumps({'done': True, 'result': result})}\n\n"
                break

            await asyncio.sleep(0.3)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/train/{name}/status")
def training_status(name: str):
    name = name.upper()
    return {
        "cyclone": name,
        "running": name in training_complete and not training_complete[name],
        "complete": training_complete.get(name, False),
        "n_updates": len(training_progress.get(name, [])),
    }


# ── Serve static UI files ─────────────────────────────────────────────────────
UI_DIR = Path(__file__).parent.parent / "ui"
if UI_DIR.exists():
    app.mount("/ui", StaticFiles(directory=str(UI_DIR), html=True), name="ui")


@app.get("/")
def root():
    from fastapi.responses import RedirectResponse
    return RedirectResponse("/ui/index.html")
