"""Shared generation, preview, split, and DeFoG export steps for the demos."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from data_generation import create_coloring_dataset
from dataset import ColoringDataset
from dataset_embeddings import precompute_embeddings
from defog_conversion import convert_to_defog_pt
from splitting import create_wl_split
from utils import get_graph
from visualization import plot_graph, plot_image


def run_demo(
    source: str | Path,
    output: str | Path,
    *,
    n_samples: int,
    n_pixels: int,
    n_nodes_min: int,
    n_nodes_max: int,
    input_image: str | None = None,
    n_colors: int = 4,
    n_workers: int | None = None,
    seed: int = 1234,
    n_preview_samples: int = 20,
    use_wl_split: bool = True,
    train_fraction: float = 0.9,
    valid_fraction: float = 0.05,
    test_fraction: float = 0.05,
    n_max_wl_test: int = 10,
    fingerprint_workers: int = 4,
    encoder_batch_size: int = 128,
    delete_source: bool = False,
) -> dict[str, Path]:
    """Run the full demo workflow with explicit or default options."""
    source, output = Path(source), Path(output)
    if input_image not in (None, "fingerprint", "embedding", "concat", "full"):
        raise ValueError(f"Unknown input_image mode: {input_image!r}")
    if n_nodes_min == n_nodes_max and n_nodes_min in (32, 64) and n_pixels == 128 and input_image in ("embedding", "concat"):
        raise ValueError(
            f"No pretrained image encoder exists for the {n_nodes_min}-node setting. "
            "Choose fingerprint, full, or None."
        )

    # 1. Generate paired images and graphs.
    create_coloring_dataset(
        source, n_samples=n_samples, n_pixels=n_pixels,
        n_nodes_min=n_nodes_min, n_nodes_max=n_nodes_max,
        n_colors=n_colors, n_workers=n_workers, seed=seed,
    )

    # 2. Show sample pairs before assigning folds.
    if n_preview_samples:
        dataset = ColoringDataset(source)
        n_preview = min(n_preview_samples, len(dataset))
        fig, axes = plt.subplots(n_preview, 2, figsize=(8, 3 * n_preview), squeeze=False)
        for row in range(n_preview):
            image = dataset[row].image
            graph, node_positions = get_graph(image)
            plot_image(image, ax=axes[row, 0], title=f"Sample {row}: image")
            plot_graph(
                graph.adjacency_matrix, graph.node_colors,
                node_positions=node_positions, ax=axes[row, 1],
                title=f"Sample {row}: graph",
            )
        fig.tight_layout()
        output.mkdir(parents=True, exist_ok=True)
        preview_path = output / "sample_preview.png"
        fig.savefig(preview_path, dpi=150)
        plt.close(fig)
        print(f"Sample preview: {preview_path}")

    # 3. Assign folds. Explicit None requests seeded random folds in conversion.
    folds = source / "folds.csv" if use_wl_split else None
    if folds is not None:
        create_wl_split(
            source, folds,
            train_fraction=train_fraction,
            valid_fraction=valid_fraction,
            test_fraction=test_fraction,
            n_max_wl_test=n_max_wl_test,
            seed=seed,
        )

    # 4. Precompute only the requested representation in dataset index order.
    precomputed = precompute_embeddings(
        source, input_image,
        fingerprint_workers=fingerprint_workers,
        encoder_batch_size=encoder_batch_size,
    )
    for kind, path in precomputed.items():
        print(f"{kind}: {path}")

    # 5. Export the three PyG folds; source cleanup happens after verification.
    paths = convert_to_defog_pt(
        source, output, folds=folds, input_image=input_image,
        delete_source=delete_source,
        train_fraction=train_fraction,
        valid_fraction=valid_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    for fold, path in paths.items():
        print(f"{fold}: {path}")
    return paths
