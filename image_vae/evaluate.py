"""Evaluate pixel and graph fidelity of VAE reconstructions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data import ImageDataset
from .metrics import boundary_mask, graph_recovery
from .module import ImageVAEModule


def main(argv: list[str] | None = None) -> dict[str, float]:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--dataset-dir", type=Path, required=True)
    p.add_argument("--n-samples", type=int, default=32, help="Number of images to inspect.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args(argv)
    dataset = ImageDataset(args.dataset_dir)
    if args.n_samples < 1 or args.batch_size < 1:
        raise ValueError("n_samples and batch_size must be positive.")
    n_samples = min(args.n_samples, len(dataset))
    indices = np.random.default_rng(args.seed).choice(len(dataset), n_samples, replace=False)
    loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=args.batch_size)
    model = ImageVAEModule.load_from_checkpoint(args.checkpoint, map_location="cpu").eval()
    if dataset.n_pixels != model.vae.n_pixels:
        raise ValueError("Dataset resolution does not match the checkpoint.")

    totals = np.zeros(5, dtype=np.float64)
    graph_errors: list[int] = []
    graph_matches: list[int] = []
    with torch.inference_mode():
        for images in loader:
            logits, _, _ = model.vae(images, sample_latent=False)
            predicted = logits.argmax(dim=1)
            boundaries = boundary_mask(images)
            totals[0] += F.cross_entropy(logits, images, reduction="sum").item()
            totals[1] += (predicted == images).sum().item()
            totals[2] += ((predicted == images) & boundaries).sum().item()
            totals[3] += images.numel()
            totals[4] += boundaries.sum().item()
            for original, reconstruction in zip(images.numpy(), predicted.numpy()):
                node_error, same_graph = graph_recovery(original, reconstruction)
                graph_errors.append(node_error)
                graph_matches.append(same_graph)
    results = {
        "cross_entropy": totals[0] / totals[3],
        "pixel_accuracy": totals[1] / totals[3],
        "boundary_accuracy": totals[2] / totals[4] if totals[4] else float("nan"),
        "mean_node_count_error": float(np.mean(graph_errors)),
        "exact_graph_fraction": float(np.mean(graph_matches)),
    }
    for name, value in results.items():
        print(f"{name}: {value:.4f}")
    return results


if __name__ == "__main__":
    main()
