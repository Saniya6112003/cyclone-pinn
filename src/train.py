"""
Training loop for CyclonePINN.

Schedule:
  Phase 1: Adam for 15 000 iterations with adaptive NTK weight balancing
  Phase 2: L-BFGS fine-tune for 500 evaluations

Adaptive weights follow Wang, Yu & Perdikaris (2022): at every balance_every
iterations, rescale w_i ← max_j(||∂L_j/∂θ||) / ||∂L_i/∂θ||  so no single
loss term dominates the gradient.
"""

import time
import torch
import torch.optim as optim
import numpy as np
from typing import Callable, Dict, List, Optional
from pathlib import Path

from src.model import CyclonePINN
from src.physics import physics_loss, sample_collocation_points
from src.data_utils import DOMAIN_M


def data_loss(model, x_obs, y_obs, u_obs, v_obs) -> torch.Tensor:
    u_pred, v_pred, _ = model(x_obs, y_obs)
    return ((u_pred - u_obs)**2 + (v_pred - v_obs)**2).mean()


def boundary_loss(model, n_boundary: int = 200, device: str = "cpu") -> torch.Tensor:
    """Wind magnitude decays to ~0 at domain edges."""
    t = torch.rand(n_boundary, device=device)
    edges = [
        (torch.full_like(t, -1.0), 2 * t - 1),
        (torch.full_like(t,  1.0), 2 * t - 1),
        (2 * t - 1, torch.full_like(t, -1.0)),
        (2 * t - 1, torch.full_like(t,  1.0)),
    ]
    loss = torch.tensor(0.0, device=device)
    for xe, ye in edges:
        u, v, _ = model(xe, ye)
        loss = loss + (u**2 + v**2).mean()
    return loss / 4.0


def _grad_norm(loss: torch.Tensor, model: CyclonePINN) -> float:
    """Compute L2 norm of gradient of `loss` w.r.t. model parameters."""
    grads = torch.autograd.grad(loss, model.parameters(), retain_graph=True, allow_unused=True)
    total = sum(g.norm()**2 for g in grads if g is not None)
    return total.sqrt().item()


def train(
    cyclone_data: dict,
    model: Optional[CyclonePINN] = None,
    n_adam: int = 15_000,
    n_lbfgs: int = 500,
    lr_adam: float = 1e-3,
    n_collocation: int = 2_000,
    balance_every: int = 1_000,
    log_every: int = 500,
    checkpoint_dir: Optional[str] = None,
    device: str = "cpu",
    progress_callback: Optional[Callable] = None,
) -> Dict:
    """
    Train the PINN on one cyclone snapshot.

    Parameters
    ----------
    cyclone_data : dict from data_utils.generate_synthetic_observations or load_era5_obs
    model        : pre-built CyclonePINN (new one created if None)
    progress_callback : called every log_every steps with (step, loss_dict)

    Returns
    -------
    dict with keys: model, history, predicted_eye_lat, predicted_eye_lon,
                    error_km (if ground truth available)
    """
    if model is None:
        model = CyclonePINN().to(device)

    meta  = cyclone_data["meta"]
    norm  = cyclone_data["norm"]
    x_obs = cyclone_data["x_obs"].to(device)
    y_obs = cyclone_data["y_obs"].to(device)
    u_obs = cyclone_data["u_obs"].to(device)
    v_obs = cyclone_data["v_obs"].to(device)

    u_scale = norm.u_scale
    p_scale = norm.p_scale

    # Adaptive weights — start equal
    w_pde  = torch.tensor(1.0, device=device)
    w_data = torch.tensor(1.0, device=device)
    w_bnd  = torch.tensor(1.0, device=device)

    history: Dict[str, List[float]] = {
        "l_pde": [], "l_data": [], "l_bnd": [], "l_total": [], "step": []
    }

    # ── Phase 1: Adam ────────────────────────────────────────────────────────
    optimizer = optim.Adam(model.parameters(), lr=lr_adam)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_adam, eta_min=1e-5)

    t0 = time.time()
    for step in range(1, n_adam + 1):
        optimizer.zero_grad()

        x_col, y_col = sample_collocation_points(n_collocation, device=device)

        l_pde  = physics_loss(model, x_col, y_col, meta["true_lat"], u_scale, p_scale, DOMAIN_M)
        l_data = data_loss(model, x_obs, y_obs, u_obs, v_obs)
        l_bnd  = boundary_loss(model, device=device)

        loss = w_pde * l_pde + w_data * l_data + w_bnd * l_bnd
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

        # NTK adaptive weight balancing
        if step % balance_every == 0:
            optimizer.zero_grad()
            x_c, y_c = sample_collocation_points(500, device=device)
            lp = physics_loss(model, x_c, y_c, meta["true_lat"], u_scale, p_scale, DOMAIN_M)
            ld = data_loss(model, x_obs, y_obs, u_obs, v_obs)
            lb = boundary_loss(model, device=device)

            gn_pde  = _grad_norm(lp, model)
            gn_data = _grad_norm(ld, model)
            gn_bnd  = _grad_norm(lb, model)

            gn_max = max(gn_pde, gn_data, gn_bnd, 1e-8)
            w_pde  = torch.tensor(gn_max / max(gn_pde,  1e-8), device=device)
            w_data = torch.tensor(gn_max / max(gn_data, 1e-8), device=device)
            w_bnd  = torch.tensor(gn_max / max(gn_bnd,  1e-8), device=device)
            optimizer.zero_grad()

        if step % log_every == 0 or step == 1:
            history["step"].append(step)
            history["l_pde"].append(l_pde.item())
            history["l_data"].append(l_data.item())
            history["l_bnd"].append(l_bnd.item())
            history["l_total"].append(loss.item())

            if progress_callback:
                progress_callback(step, {
                    "l_pde": l_pde.item(),
                    "l_data": l_data.item(),
                    "l_bnd": l_bnd.item(),
                    "phase": "adam",
                })

    adam_time = time.time() - t0

    # ── Phase 2: L-BFGS fine-tune ─────────────────────────────────────────────
    lbfgs = optim.LBFGS(model.parameters(), max_iter=20, history_size=50, tolerance_grad=1e-7)

    lbfgs_steps = [0]

    def closure():
        lbfgs.zero_grad()
        x_c, y_c = sample_collocation_points(n_collocation, device=device)
        lp   = physics_loss(model, x_c, y_c, meta["true_lat"], u_scale, p_scale, DOMAIN_M)
        ld   = data_loss(model, x_obs, y_obs, u_obs, v_obs)
        lb   = boundary_loss(model, device=device)
        loss = w_pde * lp + w_data * ld + w_bnd * lb
        loss.backward()

        lbfgs_steps[0] += 1
        if lbfgs_steps[0] % 50 == 0 and progress_callback:
            progress_callback(n_adam + lbfgs_steps[0], {
                "l_pde": lp.item(), "l_data": ld.item(), "l_bnd": lb.item(), "phase": "lbfgs"
            })
        return loss

    for _ in range(n_lbfgs // 20):
        lbfgs.step(closure)

    total_time = time.time() - t0

    # ── Extract results ───────────────────────────────────────────────────────
    model.eval()
    pred_lat, pred_lon = model.denormalise_eye(meta["true_lat"], meta["true_lon"])

    result = {
        "model": model,
        "history": history,
        "predicted_eye_lat": pred_lat,
        "predicted_eye_lon": pred_lon,
        "true_eye_lat": meta["true_lat"],
        "true_eye_lon": meta["true_lon"],
        "training_time_s": total_time,
        "adam_time_s": adam_time,
    }

    # Great-circle error in km
    result["error_km"] = haversine_km(
        pred_lat, pred_lon, meta["true_lat"], meta["true_lon"]
    )

    if checkpoint_dir:
        p = Path(checkpoint_dir)
        p.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), p / f"{cyclone_data['cyclone']}_pinn.pt")

    return result


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two (lat, lon) points."""
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi  = np.radians(lat2 - lat1)
    dlam  = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2)**2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2)**2
    return 2 * R * np.arcsin(np.sqrt(a))
