"""Compact convolutional VAE for categorical COLORING images."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvVAE(nn.Module):
    """Encode a 32-, 64-, or 128-pixel image to a tunable Gaussian latent vector."""

    def __init__(
        self,
        n_pixels: int,
        n_colors: int = 4,
        latent_dim: int = 128,
        base_channels: int = 16,
    ):
        super().__init__()
        if n_pixels not in (32, 64, 128):
            raise ValueError("n_pixels must be 32, 64, or 128 for the current presets.")
        if min(n_colors, latent_dim, base_channels) < 1:
            raise ValueError("n_colors, latent_dim, and base_channels must be positive.")
        self.n_pixels = n_pixels
        self.n_colors = n_colors
        self.latent_dim = latent_dim
        depth = int(math.log2(n_pixels // 4))
        widths = [min(base_channels * 2**level, base_channels * 8) for level in range(depth)]

        encoder = []
        in_channels = n_colors
        for width in widths:
            encoder.extend((nn.Conv2d(in_channels, width, 3, stride=2, padding=1), nn.SiLU()))
            in_channels = width
        self.encoder = nn.Sequential(*encoder)
        hidden_size = widths[-1] * 4 * 4
        self.to_mu = nn.Linear(hidden_size, latent_dim)
        self.to_logvar = nn.Linear(hidden_size, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_size)

        decoder = []
        for width in reversed(widths[:-1]):
            decoder.extend((nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(in_channels, width, 3, padding=1), nn.SiLU()))
            in_channels = width
        decoder.extend((nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(in_channels, n_colors, 3, padding=1)))
        self.decoder = nn.Sequential(*decoder)
        self.hidden_channels = widths[-1]

    def encode(self, image_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mean and log variance for a batch of integer color maps."""
        if image_ids.shape[-2:] != (self.n_pixels, self.n_pixels):
            raise ValueError(f"Expected images of size {self.n_pixels} x {self.n_pixels}.")
        one_hot = F.one_hot(image_ids.long(), self.n_colors).permute(0, 3, 1, 2).float()
        hidden = self.encoder(one_hot).flatten(1)
        return self.to_mu(hidden), self.to_logvar(hidden)

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Return categorical pixel logits of shape (batch, colors, H, W)."""
        hidden = self.from_latent(latent).view(-1, self.hidden_channels, 4, 4)
        return self.decoder(hidden)

    def forward(
        self, image_ids: torch.Tensor, sample_latent: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(image_ids)
        latent = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if sample_latent else mu
        return self.decode(latent), mu, logvar
