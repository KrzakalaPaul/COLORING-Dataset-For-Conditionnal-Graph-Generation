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
    sample: ColoringDataSample, n_colors: int, include_image: bool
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
    if include_image:
        # The leading dimension makes PyG concatenate images as [batch, H, W].
        data.image = torch.from_numpy(np.array(sample.image, copy=True)).unsqueeze(0)
    return data


def _verify_pt(path: Path, expected_count: int, include_image: bool) -> None:
    """Read a staged file back before allowing source-file deletion."""
    data, slices = torch.load(path, map_location="cpu", weights_only=False)
    required = {"x", "edge_index", "edge_attr", "y", "n_nodes"}
    if not isinstance(data, Data) or not required.issubset(data.keys()):
        raise ValueError(f"Invalid DeFoG data in {path}.")
    # PyG uses slices=None when a split contains exactly one graph.
    count = 1 if slices is None else int(slices["n_nodes"].numel()) - 1
    if count != expected_count:
        raise ValueError(f"Wrong graph count in {path}.")
    if ("image" in data) != include_image:
        raise ValueError(f"Wrong image-field presence in {path}.")
    if include_image and data.image.shape[0] != expected_count:
        raise ValueError(f"Wrong image count in {path}.")


def convert_to_defog_pt(
    source_directory: str | Path,
    output_directory: str | Path,
    folds: str | Path | None,
    *,
    include_image: bool = True,
    delete_source: bool = False,
    train_fraction: float = 0.9,
    valid_fraction: float = 0.05,
    test_fraction: float = 0.05,
    seed: int | None = None,
) -> dict[str, Path]:
    """Write ``train.pt``, ``val.pt``, and ``test.pt`` from a COLORING dataset.

    ``folds`` is required: pass a COLORING folds CSV for its WL-aware assignment,
    or explicitly pass ``None`` to use the seeded random fractions. The ``valid``
    CSV label maps to DeFoG's ``val.pt``. ``include_image=False`` omits images
    for unconditional graph training. Each output is a PyG ``(data, slices)``
    pair with one-hot node colors, directed copies of undirected edges, binary
    one-hot edge attributes, and optional uint8 images of shape ``[1, H, W]``.

    When ``delete_source=True``, delete only the four source NPY files,
    ``summary.json``, and the supplied folds CSV if it lies inside the source
    directory. Deletion happens after all three outputs are written and read
    back successfully; unrelated files and external CSVs are retained.
    """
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
            data_list = [
                _to_pyg_data(dataset[int(index)], n_colors, include_image)
                for index in indices
            ]
            data, slices = InMemoryDataset.collate(data_list)
            torch.save((data, slices), staged / _OUTPUT_NAMES[fold])
            del data_list, data, slices

        for fold, indices in indices_by_fold.items():
            _verify_pt(staged / _OUTPUT_NAMES[fold], len(indices), include_image)
        for fold, path in paths.items():
            os.replace(staged / _OUTPUT_NAMES[fold], path)

    if delete_source:
        del dataset  # Close references to the source memory maps before cleanup.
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
