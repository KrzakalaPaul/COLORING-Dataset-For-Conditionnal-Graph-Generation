"""Generate an independent pretraining corpus and fit an image-only VAE.

Run from the repository root with ``python -m image_vae.train --help``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightning.pytorch as pl
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from data_generation import create_coloring_dataset

from .data import ImageDataModule, ImageDataset
from .module import ImageVAEModule
from .preview import ReconstructionPreview


PRESETS = {
    "tiny": (32, 8),
    "small": (64, 16),
    "large": (128, 64),
}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preset", choices=PRESETS, default="small")
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--generate-samples", type=int, default=0, help="Create a fresh, separate pretraining corpus; 0 reads an existing one.")
    p.add_argument("--generation-seed", type=int, default=2027)
    p.add_argument("--generation-workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--scheduler-steps", type=int, default=10_000)
    p.add_argument("--min-learning-rate", type=float, default=1e-5)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--base-channels", type=int, default=16)
    p.add_argument("--kl-weight", type=float, default=1e-3)
    p.add_argument("--boundary-weight", type=float, default=2.0)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--test-fraction", type=float, default=0.1)
    p.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    p.add_argument("--seed", type=int, default=1234, help="Training and validation split seed.")
    p.add_argument("--accelerator", choices=("auto", "cpu", "gpu"), default="auto")
    p.add_argument("--wandb-project", default="coloring-image-vae")
    p.add_argument("--wandb-entity", default=None)
    p.add_argument("--wandb-name", default=None)
    p.add_argument(
        "--wandb-mode", choices=("online", "offline", "disabled"), default="online",
        help="Use offline for a local W&B run or disabled for CSV logs only.",
    )
    return p


def main(argv: list[str] | None = None) -> Path:
    args = parser().parse_args(argv)
    n_pixels, n_nodes = PRESETS[args.preset]
    for name in ("epochs", "batch_size", "latent_dim", "base_channels"):
        if getattr(args, name) < 1:
            raise ValueError(f"{name} must be positive.")
    if args.learning_rate <= 0 or args.kl_weight < 0 or args.boundary_weight < 1:
        raise ValueError("Need learning_rate > 0, kl_weight >= 0, boundary_weight >= 1.")
    if args.scheduler_steps < 1 or not 0 <= args.min_learning_rate <= args.learning_rate:
        raise ValueError("Need scheduler_steps > 0 and 0 <= min_learning_rate <= learning_rate.")
    if args.generate_samples:
        if args.generate_samples < 3 or (args.dataset_dir / "images.npy").exists():
            raise ValueError("Generate at least three samples into a fresh dataset directory.")
        create_coloring_dataset(
            args.dataset_dir,
            n_samples=args.generate_samples,
            n_pixels=n_pixels,
            n_nodes_min=n_nodes,
            n_nodes_max=n_nodes,
            n_colors=4,
            n_workers=args.generation_workers,
            seed=args.generation_seed,
        )

    images = ImageDataset(args.dataset_dir)
    if images.n_pixels != n_pixels:
        raise ValueError(f"{args.preset} expects {n_pixels}-pixel images.")
    summary_path = args.dataset_dir / "summary.json"
    if summary_path.exists():
        with summary_path.open(encoding="utf-8") as file:
            parameters = json.load(file)["parameters"]
        if parameters["n_nodes_min"] != n_nodes or parameters["n_nodes_max"] != n_nodes:
            raise ValueError(f"{args.preset} expects exactly {n_nodes} generated nodes.")
        n_colors = int(parameters["n_colors"])
    else:
        n_colors = 4

    pl.seed_everything(args.seed, workers=True)
    data = ImageDataModule(
        args.dataset_dir,
        batch_size=args.batch_size,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    model = ImageVAEModule(
        n_pixels=n_pixels,
        n_colors=n_colors,
        latent_dim=args.latent_dim,
        base_channels=args.base_channels,
        learning_rate=args.learning_rate,
        scheduler_steps=args.scheduler_steps,
        min_learning_rate=args.min_learning_rate,
        kl_weight=args.kl_weight,
        boundary_weight=args.boundary_weight,
    )
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config = {**vars(args), "dataset_dir": str(args.dataset_dir), "run_dir": str(args.run_dir)}
    with (args.run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, sort_keys=True)
    checkpoint = ModelCheckpoint(
        dirpath=args.run_dir / "checkpoints",
        filename="best",
        monitor="val/loss",
        mode="min",
        save_top_k=1,
        save_last=True,
    )
    loggers = [CSVLogger(args.run_dir, name="logs")]
    wandb_logger = None
    if args.wandb_mode != "disabled":
        from lightning.pytorch.loggers import WandbLogger

        wandb_logger = WandbLogger(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_name,
            group=args.preset,
            save_dir=args.run_dir,
            offline=args.wandb_mode == "offline",
            log_model=False,
        )
        wandb_logger.log_hyperparams(config)
        loggers.append(wandb_logger)
    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=1,
        logger=loggers,
        callbacks=[
            checkpoint,
            LearningRateMonitor(logging_interval="step"),
            ReconstructionPreview(args.run_dir / "previews"),
        ],
        log_every_n_steps=1,
        enable_model_summary=False,
    )
    try:
        trainer.fit(model, datamodule=data)
    finally:
        if wandb_logger is not None:
            wandb_logger.experiment.finish()
    print(f"Best checkpoint: {checkpoint.best_model_path}")
    return Path(checkpoint.best_model_path)


if __name__ == "__main__":
    main()
