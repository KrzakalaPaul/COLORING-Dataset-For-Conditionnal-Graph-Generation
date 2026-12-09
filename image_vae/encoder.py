"""Lightweight deterministic encoder extracted from a trained COLORING VAE."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import ConvVAE


class MeanImageEncoder(nn.Module):
    """Return the VAE posterior mean without retaining its decoder or logvar head."""

    def __init__(
        self, n_pixels: int, n_colors: int = 4, latent_dim: int = 128,
        base_channels: int = 32,
    ):
        super().__init__()
        vae = ConvVAE(n_pixels, n_colors, latent_dim, base_channels)
        self.encoder = vae.encoder
        self.to_mu = vae.to_mu
        self.n_pixels = n_pixels
        self.n_colors = n_colors
        self.latent_dim = latent_dim

    def forward(self, image_ids: torch.Tensor) -> torch.Tensor:
        if image_ids.shape[-2:] != (self.n_pixels, self.n_pixels):
            raise ValueError(f"Expected images of size {self.n_pixels} x {self.n_pixels}.")
        one_hot = F.one_hot(image_ids.long(), self.n_colors).permute(0, 3, 1, 2).float()
        return self.to_mu(self.encoder(one_hot).flatten(1))


def load_encoder(path: str | Path, device: str | torch.device = "cpu") -> MeanImageEncoder:
    """Load a tracked mean-encoder artifact using tensor-only PyTorch loading."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = MeanImageEncoder(**payload["config"])
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval()
