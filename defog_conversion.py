"""Export COLORING arrays as DeFoG-style processed PyG split files.

The output files contain ``(data, slices)`` pairs, as expected by DeFoG's
``InMemoryDataset`` loaders. PyTorch and PyTorch Geometric are needed only for
this optional conversion workflow.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data, InMemoryDataset

try:  # Support package and direct repository-module imports.
    from .dataset import ColoringDataSample, ColoringDataset
except ImportError:
    from dataset import ColoringDataSample, ColoringDataset


_SOURCE_FILES = (
    "images.npy",
    "adjacency_matrices.npy",
    "node_colors.npy",
    "n_nodes.npy",
    "summary.json",
    "fingerprints.npy",
    "image_embeddings.npy",
)
_FOLDS = ("train", "valid", "test")
_OUTPUT_NAMES = {"train": "train.pt", "valid": "val.pt", "test": "test.pt"}


def _random_folds(
    n_samples: int,
    train_fraction: float,
    valid_fraction: float,
    test_fraction: float,
    seed: int | None,
) -> np.ndarray:
    """Assign a seeded random split when the caller explicitly passes no CSV."""
    fractions = (train_fraction, valid_fraction, test_fraction)
    if any(not np.isfinite(value) or value <= 0 for value in fractions):
        raise ValueError("All three split fractions must be positive and finite.")
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError("Split fractions must sum to one.")

    sizes = (
        int(round(n_samples * train_fraction)),
        int(round(n_samples * valid_fraction)),
    )
    counts = (*sizes, n_samples - sum(sizes))
    if min(counts) < 1:
        raise ValueError("Each DeFoG split needs at least one graph.")

    order = np.random.default_rng(seed).permutation(n_samples)
    labels = np.empty(n_samples, dtype="<U5")
    train_end, valid_end = sizes[0], sum(sizes)
    labels[order[:train_end]] = "train"
    labels[order[train_end:valid_end]] = "valid"
    labels[order[valid_end:]] = "test"
    return labels


def _to_pyg_data(
    sample: ColoringDataSample, n_colors: int, input_image: str | None,
    representation: np.ndarray | None = None,
) -> Data:
    """Convert one unpadded image/graph pair to DeFoG's PyG graph fields."""
    colors = torch.from_numpy(np.array(sample.node_colors, dtype=np.int64))
    rows, columns = np.nonzero(sample.adjacency_matrix)
    edge_index = torch.from_numpy(np.stack((rows, columns)).astype(np.int64))
    edge_attr = torch.zeros((edge_index.size(1), 2), dtype=torch.float32)
    edge_attr[:, 1] = 1.0
    data = Data(
        x=F.one_hot(colors, num_classes=n_colors).float(),
        edge_index=edge_index,
        edge_attr=edge_attr,
        y=torch.empty((1, 0), dtype=torch.float32),
        n_nodes=torch.tensor([sample.n_nodes], dtype=torch.long),
    )
    if input_image == "full":
        # The leading dimension makes PyG concatenate images as [batch, H, W].
        data.image = torch.from_numpy(np.array(sample.image, copy=True)).unsqueeze(0)
    elif input_image is not None:
        # A leading dimension likewise batches fixed-size vectors as [batch, D].
        data.image = torch.from_numpy(
            np.asarray(representation, dtype=np.float32).copy()
        ).unsqueeze(0)
    return data


def _verify_pt(
    path: Path, expected_count: int, input_image: str | None,
    feature_dim: int | None,
) -> None:
    """Read a staged file back before allowing source-file deletion."""
    data, slices = torch.load(path, map_location="cpu", weights_only=False)
    required = {"x", "edge_index", "edge_attr", "y", "n_nodes"}
    if not isinstance(data, Data) or not required.issubset(data.keys()):
        raise ValueError(f"Invalid DeFoG data in {path}.")
    # PyG uses slices=None when a split contains exactly one graph.
    count = 1 if slices is None else int(slices["n_nodes"].numel()) - 1
    if count != expected_count:
        raise ValueError(f"Wrong graph count in {path}.")
    if ("image" in data) != (input_image is not None):
        raise ValueError(f"Wrong image-field presence in {path}.")
    if input_image is not None:
        if data.image.shape[0] != expected_count:
            raise ValueError(f"Wrong image/feature count in {path}.")
        if feature_dim is not None and (
            data.image.ndim != 2 or data.image.shape[1] != feature_dim
        ):
            raise ValueError(f"Wrong feature dimension in {path}.")


def convert_to_defog_pt(
    source_directory: str | Path,
    output_directory: str | Path,
    folds: str | Path | None,
    *,
    input_image: str | None = None,
    include_image: bool | None = None,
    delete_source: bool = False,
    train_fraction: float = 0.9,
    valid_fraction: float = 0.05,
    test_fraction: float = 0.05,
    seed: int | None = None,
) -> dict[str, Path]:
    """Write ``train.pt``, ``val.pt``, and ``test.pt`` from a COLORING dataset.

    ``folds`` is required: pass a COLORING folds CSV for its WL-aware assignment,
    or explicitly pass ``None`` to use the seeded random fractions. The ``valid``
    CSV label maps to DeFoG's ``val.pt``. ``input_image=None`` omits the image
    field; ``full`` stores uint8 pixels, while ``fingerprint``, ``embedding``,
    and ``concat`` store precomputed float32 vectors under the same field.
    ``include_image`` remains as a compatibility alias for ``full`` or None.
    Each output is a PyG ``(data, slices)`` pair with one-hot node colors,
    directed copies of undirected edges, and binary one-hot edge attributes.

    When ``delete_source=True``, delete only the four source NPY files,
    ``summary.json``, precomputed embeddings, and the supplied folds CSV if inside the source
    directory. Deletion happens after all three outputs are written and read
    back successfully; unrelated files and external CSVs are retained.
    """
    if input_image not in (None, "fingerprint", "embedding", "concat", "full"):
        raise ValueError(f"Unknown input_image mode: {input_image!r}")
    if include_image is not None:
        if input_image is not None:
            raise ValueError("Use input_image or include_image, not both.")
        input_image = "full" if include_image else None
    source = Path(source_directory)
    output = Path(output_directory)
    dataset = ColoringDataset(source, folds_csv=folds)
    labels = (
        dataset.folds
        if folds is not None
        else _random_folds(
            len(dataset), train_fraction, valid_fraction, test_fraction, seed
        )
    )
    indices_by_fold = {fold: np.flatnonzero(labels == fold) for fold in _FOLDS}
    if any(len(indices) == 0 for indices in indices_by_fold.values()):
        raise ValueError("Each DeFoG split needs at least one graph.")

    fingerprints = None
    embeddings = None
    if input_image in ("fingerprint", "concat"):
        fingerprints = np.load(source / "fingerprints.npy", mmap_mode="r")
        if fingerprints.ndim != 2 or fingerprints.shape[0] != len(dataset):
            raise ValueError("fingerprints.npy must have one row per sample.")
    if input_image in ("embedding", "concat"):
        embeddings = np.load(source / "image_embeddings.npy", mmap_mode="r")
        if embeddings.ndim != 2 or embeddings.shape[0] != len(dataset):
            raise ValueError("image_embeddings.npy must have one row per sample.")
    feature_dim = None
    if input_image in ("fingerprint", "embedding", "concat"):
        feature_dim = (
            (fingerprints.shape[1] if fingerprints is not None else 0)
            + (embeddings.shape[1] if embeddings is not None else 0)
        )

    n_colors = int(np.max(dataset.node_colors)) + 1
    summary_path = source / "summary.json"
    if summary_path.exists():
        with summary_path.open(encoding="utf-8") as file:
            declared_colors = json.load(file).get("parameters", {}).get("n_colors", 0)
        n_colors = max(n_colors, int(declared_colors))
    output.mkdir(parents=True, exist_ok=True)
    paths = {fold: output / name for fold, name in _OUTPUT_NAMES.items()}
    with TemporaryDirectory(prefix=".defog-export-", dir=output) as stage_dir:
        staged = Path(stage_dir)
        for fold, indices in indices_by_fold.items():
            data_list = []
            for index in indices:
                index = int(index)
                parts = []
                if embeddings is not None:
                    parts.append(embeddings[index])
                if fingerprints is not None:
                    parts.append(fingerprints[index])
                representation = np.concatenate(parts) if parts else None
                data_list.append(_to_pyg_data(
                    dataset[index], n_colors, input_image, representation
                ))
            data, slices = InMemoryDataset.collate(data_list)
            torch.save((data, slices), staged / _OUTPUT_NAMES[fold])
            del data_list, data, slices

        for fold, indices in indices_by_fold.items():
            _verify_pt(staged / _OUTPUT_NAMES[fold], len(indices), input_image, feature_dim)
        for fold, path in paths.items():
            os.replace(staged / _OUTPUT_NAMES[fold], path)

    if delete_source:
        del dataset  # Close references to the source memory maps before cleanup.
        del fingerprints, embeddings
        for filename in _SOURCE_FILES:
            (source / filename).unlink(missing_ok=True)
        if folds is not None:
            csv_path = Path(folds)
            try:
                csv_path.resolve().relative_to(source.resolve())
            except ValueError:
                pass  # An external fold CSV belongs to its caller.
            else:
                csv_path.unlink(missing_ok=True)
    return paths
