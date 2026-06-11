"""
Physics residuals for the PINN loss.

Two governing equations are enforced at collocation points:
  1. Geostrophic / gradient wind balance (momentum)
  2. Mass continuity (incompressible surface flow)

All derivatives are computed via PyTorch autograd — no finite differences.
Physical units: x/y in metres, u/v in m/s, p in Pa.
Normalised network outputs are rescaled here before forming residuals.
"""

import torch
from typing import Tuple

OMEGA = 7.2921e-5   # Earth rotation rate (rad/s)
RHO   = 1.225       # Surface air density (kg/m³)


def coriolis_parameter(lat_deg: float) -> float:
    """f = 2Ω sin(lat)"""
    return 2.0 * OMEGA * torch.tensor(lat_deg).deg2rad().sin().item()


def compute_pde_residuals(
    model,
    x_col: torch.Tensor,
    y_col: torch.Tensor,
    lat_centre: float,
    u_scale: float,
    p_scale: float,
    domain_m: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute PDE residuals at collocation points.

    Parameters
    ----------
    x_col, y_col : normalised coordinates in [-1,1], with grad enabled
    lat_centre   : domain centre latitude for Coriolis
    u_scale      : m/s per normalised wind unit
    p_scale      : Pa per normalised pressure unit
    domain_m     : physical domain half-width in metres (500 km → 500_000)

    Returns
    -------
    r_cont  : continuity residual  (N,)
    r_mom_x : x-momentum residual  (N,)
    r_mom_y : y-momentum residual  (N,)
    """
    f = coriolis_parameter(lat_centre)

    x_col = x_col.requires_grad_(True)
    y_col = y_col.requires_grad_(True)

    u_n, v_n, p_n = model(x_col, y_col)

    # Scale to physical units
    u = u_n * u_scale
    v = v_n * u_scale
    p = p_n * p_scale

    # Compute all 6 first-order derivatives in 3 backward passes (not 4).
    # Each pass requests both x and y derivatives simultaneously — saves ~25% of
    # autograd overhead, which dominates training time on CPU.
    du_dx, _      = torch.autograd.grad(u.sum(), [x_col, y_col], create_graph=True, retain_graph=True)
    _,      dv_dy = torch.autograd.grad(v.sum(), [x_col, y_col], create_graph=True, retain_graph=True)
    dp_dx,  dp_dy = torch.autograd.grad(p.sum(), [x_col, y_col], create_graph=True, retain_graph=True)

    du_dx = du_dx / domain_m
    dv_dy = dv_dy / domain_m
    dp_dx = dp_dx / domain_m
    dp_dy = dp_dy / domain_m

    # Continuity: ∂u/∂x + ∂v/∂y = 0
    r_cont = du_dx + dv_dy

    # Momentum (geostrophic balance):
    #   fv = (1/ρ) ∂p/∂x   →  r_x = fv − (1/ρ)∂p/∂x
    #  −fu = (1/ρ) ∂p/∂y   →  r_y = fu + (1/ρ)∂p/∂y
    r_mom_x = f * v - (1.0 / RHO) * dp_dx
    r_mom_y = f * u + (1.0 / RHO) * dp_dy

    return r_cont, r_mom_x, r_mom_y


def physics_loss(
    model,
    x_col: torch.Tensor,
    y_col: torch.Tensor,
    lat_centre: float,
    u_scale: float,
    p_scale: float,
    domain_m: float,
) -> torch.Tensor:
    """Mean squared PDE residual across all collocation points."""
    r_cont, r_mom_x, r_mom_y = compute_pde_residuals(
        model, x_col, y_col, lat_centre, u_scale, p_scale, domain_m
    )
    return (r_cont**2 + r_mom_x**2 + r_mom_y**2).mean()


def sample_collocation_points(
    n_total: int = 2000,
    inner_fraction: float = 0.2,
    device: str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample collocation points with 5× higher density in the outer 60% of the
    domain (outer cyclone bands carry more information about eye location).

    n_inner = n_total * inner_fraction (spread over the central 40% radius)
    n_outer = n_total * (1 - inner_fraction) (spread over the outer 60%)
    """
    n_inner = int(n_total * inner_fraction)
    n_outer = n_total - n_inner

    # Inner points — small radius around origin
    r_inner = torch.rand(n_inner) * 0.4            # r ∈ [0, 0.4]
    theta_inner = torch.rand(n_inner) * 2 * torch.pi
    x_inner = r_inner * torch.cos(theta_inner)
    y_inner = r_inner * torch.sin(theta_inner)

    # Outer points — annulus from 0.4 to 1.0 (clipped to square domain)
    x_outer = torch.empty(0)
    y_outer = torch.empty(0)
    while x_outer.shape[0] < n_outer:
        batch = 3 * n_outer
        xb = torch.rand(batch) * 2 - 1
        yb = torch.rand(batch) * 2 - 1
        r = torch.sqrt(xb**2 + yb**2)
        mask = r >= 0.4
        x_outer = torch.cat([x_outer, xb[mask]])
        y_outer = torch.cat([y_outer, yb[mask]])
    x_outer = x_outer[:n_outer]
    y_outer = y_outer[:n_outer]

    x = torch.cat([x_inner, x_outer]).to(device)
    y = torch.cat([y_inner, y_outer]).to(device)
    return x, y
