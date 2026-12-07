"""Save fixed held-out image/reconstruction comparisons after each epoch."""

from __future__ import annotations

import math
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from visualization import _resolve_cmap


class ReconstructionPreview(pl.Callback):
    """Plot the first 20 unaugmented test images and deterministic reconstructions."""

    def __init__(self, output_dir: str | Path):
        super().__init__()
        self.output_dir = Path(output_dir)
        self._images: torch.Tensor | None = None

    def on_validation_epoch_end(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule
    ) -> None:
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        if self._images is None:
            test_set = trainer.datamodule.test_set
            self._images = torch.stack(
                [test_set[index] for index in range(min(20, len(test_set)))]
            )
        with torch.inference_mode():
            images = self._images.to(pl_module.device)
            logits, _, _ = pl_module.vae(images, sample_latent=False)
            reconstructed = logits.argmax(dim=1).cpu().numpy()
        original = self._images.numpy()
        n_samples = len(original)
        pairs_per_row = min(5, n_samples)
        n_rows = math.ceil(n_samples / pairs_per_row)
        fig, axes = plt.subplots(
            n_rows, 2 * pairs_per_row,
            figsize=(2.2 * 2 * pairs_per_row, 2.2 * n_rows),
            squeeze=False,
        )
        cmap = _resolve_cmap(None, pl_module.vae.n_colors)
        for row in axes:
            for ax in row:
                ax.set_axis_off()
        for index in range(n_samples):
            row, pair = divmod(index, pairs_per_row)
            for column, image, label in (
                (2 * pair, original[index], "input"),
                (2 * pair + 1, reconstructed[index], "reconstruction"),
            ):
                ax = axes[row, column]
                ax.imshow(image, cmap=cmap, vmin=0, vmax=pl_module.vae.n_colors - 1,
                          interpolation="nearest")
                ax.set_title(f"{index + 1}: {label}", fontsize=8)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        path = self.output_dir / f"epoch_{trainer.current_epoch + 1:04d}.png"
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        for logger in trainer.loggers:
            if isinstance(logger, WandbLogger):
                logger.log_image("test/reconstructions", [str(path)], step=trainer.global_step)
