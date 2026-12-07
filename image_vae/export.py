"""Export deterministic image embeddings aligned with ``images.npy`` indices."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ImageDataset
from .module import ImageVAEModule


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args(argv)
    if args.batch_size < 1:
        raise ValueError("batch_size must be positive.")
    dataset = ImageDataset(args.dataset_dir)
    model = ImageVAEModule.load_from_checkpoint(args.checkpoint, map_location="cpu").eval()
    if dataset.n_pixels != model.vae.n_pixels:
        raise ValueError("Dataset resolution does not match the checkpoint.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(dataset), model.vae.latent_dim)
    with TemporaryDirectory(prefix=".embedding-export-", dir=args.output.parent) as temp:
        staged = Path(temp) / "embeddings.npy"
        embeddings = np.lib.format.open_memmap(
            staged, mode="w+", dtype=np.float32, shape=shape
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        offset = 0
        with torch.inference_mode():
            for images in loader:
                batch = model(images).numpy()
                embeddings[offset : offset + len(batch)] = batch
                offset += len(batch)
        embeddings.flush()
        del embeddings
        os.replace(staged, args.output)
    print(f"Saved {shape} embeddings to {args.output}")
    return args.output


if __name__ == "__main__":
    main()
