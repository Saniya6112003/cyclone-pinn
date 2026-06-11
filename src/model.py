"""
CyclonePINN: Physics-Informed Neural Network for cyclone eye detection.
Eye position (x0, y0) is a learnable nn.Parameter, not a heuristic.
"""

import torch
import torch.nn as nn
import numpy as np


class FourierEmbedding(nn.Module):
    """Random Fourier feature embedding (Wang et al. 2021)."""

    def __init__(self, in_features: int = 2, n_frequencies: int = 64, sigma: float = 2.0):
        super().__init__()
        B = torch.randn(in_features, n_frequencies) * sigma
        self.register_buffer("B", B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = x @ self.B
        return torch.cat([torch.sin(2 * np.pi * proj), torch.cos(2 * np.pi * proj)], dim=-1)


class CyclonePINN(nn.Module):
    """
    PINN that simultaneously reconstructs the full wind / pressure field
    and localises the cyclone eye as a learnable parameter.

    Inputs:  (x, y)  — normalised spatial coords in [-1, 1]
    Outputs: (u, v, p) — wind components (normalised) and pressure (normalised)
    Learnable: eye_x, eye_y — eye centre in normalised coords
    """

    def __init__(
        self,
        n_frequencies: int = 64,
        hidden_size: int = 256,
        n_layers: int = 4,
        sigma: float = 2.0,
    ):
        super().__init__()
        self.fourier = FourierEmbedding(2, n_frequencies, sigma)

        embedding_dim = 2 * n_frequencies
        layers: list = []
        in_size = embedding_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(in_size, hidden_size))
            layers.append(nn.Tanh())
            in_size = hidden_size
        layers.append(nn.Linear(hidden_size, 3))  # u, v, p
        self.net = nn.Sequential(*layers)

        # Eye position — starts at domain centre, converges during training
        self.eye_x = nn.Parameter(torch.tensor(0.0))
        self.eye_y = nn.Parameter(torch.tensor(0.0))

        self._init_weights()

    def _init_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        """
        x, y: (N,) tensors of normalised coordinates.
        Returns u, v, p each of shape (N,).
        """
        xy = torch.stack([x, y], dim=-1)
        emb = self.fourier(xy)
        out = self.net(emb)
        return out[..., 0], out[..., 1], out[..., 2]

    def get_eye_normalised(self):
        """Return eye position clamped to the valid domain [-1, 1]."""
        ex = torch.clamp(self.eye_x, -1.0, 1.0)
        ey = torch.clamp(self.eye_y, -1.0, 1.0)
        return ex, ey

    def denormalise_eye(self, lat_centre: float, lon_centre: float, domain_km: float = 500.0):
        """Convert normalised eye coords back to (lat, lon)."""
        ex, ey = self.get_eye_normalised()
        ex = ex.item()
        ey = ey.item()
        km_per_deg_lat = 111.0
        km_per_deg_lon = 111.0 * np.cos(np.radians(lat_centre))
        half = domain_km / 2.0
        lat = lat_centre + (ey * half) / km_per_deg_lat
        lon = lon_centre + (ex * half) / km_per_deg_lon
        return lat, lon
