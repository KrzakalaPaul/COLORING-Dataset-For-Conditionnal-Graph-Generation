"""Lightning training module for the image-only categorical VAE."""

from __future__ import annotations

import math

import lightning.pytorch as pl
import torch
import torch.nn.functional as F

from .metrics import boundary_mask, pixel_accuracies
from .model import ConvVAE


class ImageVAEModule(pl.LightningModule):
    """Optimize categorical reconstruction and a Gaussian latent prior."""

    def __init__(
        self,
        n_pixels: int,
        n_colors: int = 4,
        latent_dim: int = 128,
        base_channels: int = 16,
        learning_rate: float = 1e-3,
        scheduler_steps: int = 10_000,
        min_learning_rate: float = 1e-5,
        kl_weight: float = 1e-4,
        boundary_weight: float = 2.0,
        color_balance_power: float = 0.0,
        component_balance_power: float = 0.0,
        edge_loss_weight: float = 0.0,
        deterministic_train: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.vae = ConvVAE(n_pixels, n_colors, latent_dim, base_channels)

    def forward(self, image_ids: torch.Tensor) -> torch.Tensor:
        """Return deterministic ``latent_dim``-wide posterior means."""
        return self.vae.encode(image_ids)[0]

    def _step(
        self, batch: torch.Tensor | tuple[torch.Tensor, torch.Tensor], stage: str
    ) -> torch.Tensor:
        images, component_areas = batch if isinstance(batch, (tuple, list)) else (batch, None)
        logits, mu, logvar = self.vae(
            images, sample_latent=stage == "train" and not self.hparams.deterministic_train
        )
        pixel_loss = F.cross_entropy(logits, images.long(), reduction="none")
        weights = 1 + (self.hparams.boundary_weight - 1) * boundary_mask(images).float()
        if self.hparams.color_balance_power:
            color_counts = F.one_hot(images.long(), self.vae.n_colors).sum(dim=(1, 2))
            reference = images.shape[-2] * images.shape[-1] / self.vae.n_colors
            color_weights = (reference / color_counts.clamp_min(1)).pow(
                self.hparams.color_balance_power
            )
            weights = weights * color_weights.gather(
                1, images.flatten(1).long()
            ).reshape_as(images)
        if self.hparams.component_balance_power and component_areas is not None:
            component_weights = component_areas.float().clamp_min(1).pow(
                -self.hparams.component_balance_power
            )
            component_weights = component_weights / component_weights.mean(
                dim=(1, 2), keepdim=True
            )
            weights = weights * component_weights
        reconstruction = (pixel_loss * weights).sum() / weights.sum()
        edge_loss = logits.new_zeros(())
        if self.hparams.edge_loss_weight:
            probabilities = logits.softmax(dim=1)
            horizontal_prob = 1 - (
                probabilities[:, :, :, 1:] * probabilities[:, :, :, :-1]
            ).sum(dim=1)
            vertical_prob = 1 - (
                probabilities[:, :, 1:, :] * probabilities[:, :, :-1, :]
            ).sum(dim=1)
            horizontal_target = (images[:, :, 1:] != images[:, :, :-1]).float()
            vertical_target = (images[:, 1:, :] != images[:, :-1, :]).float()
            edge_terms = []
            edge_weights = []
            for prediction, target in (
                (horizontal_prob, horizontal_target),
                (vertical_prob, vertical_target),
            ):
                boundary_weights = 1 + 3 * target
                edge_terms.append(
                    (F.binary_cross_entropy(prediction.clamp(1e-6, 1 - 1e-6), target, reduction="none")
                     * boundary_weights).sum()
                )
                edge_weights.append(boundary_weights.sum())
            edge_loss = sum(edge_terms) / sum(edge_weights)
        kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1).mean()
        kl_contribution = self.hparams.kl_weight * kl
        edge_contribution = self.hparams.edge_loss_weight * edge_loss
        loss = reconstruction + edge_contribution + kl_contribution
        accuracy, boundary_accuracy = pixel_accuracies(logits, images)
        for name, value in (
            ("loss", loss),
            ("reconstruction", reconstruction),
            ("cross_entropy", pixel_loss.mean()),
            ("edge_loss", edge_loss),
            ("edge_contribution", edge_contribution),
            ("kl", kl),
            ("kl_contribution", kl_contribution),
            ("pixel_accuracy", accuracy),
            ("boundary_accuracy", boundary_accuracy),
        ):
            self.log(f"{stage}/{name}", value, on_step=False, on_epoch=True, batch_size=len(images), prog_bar=name in ("loss", "boundary_accuracy"))
        return loss

    def training_step(
        self, batch: torch.Tensor | tuple[torch.Tensor, torch.Tensor], batch_idx: int
    ) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, images: torch.Tensor, batch_idx: int) -> None:
        self._step(images, "val")

    def configure_optimizers(self) -> dict:
        """Decay AdamW's rate by optimizer step, then hold at the minimum."""
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.hparams.learning_rate)
        floor = self.hparams.min_learning_rate / self.hparams.learning_rate

        def cosine_factor(step: int) -> float:
            progress = min(step, self.hparams.scheduler_steps) / self.hparams.scheduler_steps
            return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, cosine_factor)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step", "name": "learning_rate"},
        }
