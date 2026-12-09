"""Precompute COLORING graph fingerprints and image-encoder embeddings.

Outputs are float32 NumPy arrays in the original dataset index order. They are
saved atomically in the source directory by default and can be used by the
DeFoG converter for any later split of that dataset.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from tqdm.auto import tqdm

from graph_fingerprint import GraphFingerprint, VOCABULARIES, load_vocabulary
from image_vae.encoder import load_encoder


ROOT = Path(__file__).resolve().parent
ENCODER_ARTIFACTS = {
    (32, 8): ROOT / "artifacts" / "coloring_embeddings" / "encoder_8.pt",
    (64, 16): ROOT / "artifacts" / "coloring_embeddings" / "encoder_16.pt",
}
_WORKER_ADJACENCY = None
_WORKER_COLORS = None
_WORKER_COUNTS = None
_WORKER_FINGERPRINT = None


def _init_fingerprint_worker(dataset_dir: str, vocabulary_path: str) -> None:
    global _WORKER_ADJACENCY, _WORKER_COLORS, _WORKER_COUNTS, _WORKER_FINGERPRINT
    source = Path(dataset_dir)
    _WORKER_ADJACENCY = np.load(source / "adjacency_matrices.npy", mmap_mode="r")
    _WORKER_COLORS = np.load(source / "node_colors.npy", mmap_mode="r")
    _WORKER_COUNTS = np.load(source / "n_nodes.npy", mmap_mode="r")
    _WORKER_FINGERPRINT = GraphFingerprint(vocabulary_path)


def _fingerprint_chunk(bounds: tuple[int, int]) -> tuple[int, np.ndarray]:
    start, stop = bounds
    vectors = np.empty((stop - start, _WORKER_FINGERPRINT.dimension), dtype=np.float32)
    for row, index in enumerate(range(start, stop)):
        count = int(_WORKER_COUNTS[index])
        vectors[row] = _WORKER_FINGERPRINT(
            _WORKER_ADJACENCY[index, :count, :count],
            _WORKER_COLORS[index, :count],
        )
    return start, vectors


def precompute_fingerprints(
    dataset_dir: str | Path,
    *,
    output: str | Path | None = None,
    vocabulary_path: str | Path | None = None,
    workers: int = 4,
    chunk_size: int = 128,
) -> Path:
    """Compute fixed-vocabulary graph vectors with multiple worker processes."""
    source = Path(dataset_dir)
    output = Path(output) if output is not None else source / "fingerprints.npy"
    if workers < 1 or chunk_size < 1:
        raise ValueError("workers and chunk_size must be positive.")
    counts = np.load(source / "n_nodes.npy", mmap_mode="r")
    n_samples = len(counts)
    if not n_samples:
        raise ValueError("The source dataset is empty.")
    if vocabulary_path is None:
        vocabulary_nodes = next(
            (nodes for nodes in VOCABULARIES if nodes >= int(np.max(counts))), None
        )
        if vocabulary_nodes is None:
            raise ValueError("No fixed vocabulary supports graphs with more than 64 nodes.")
        vocabulary_path = VOCABULARIES[vocabulary_nodes]
    vocabulary = load_vocabulary(vocabulary_path)
    if int(np.max(counts)) > vocabulary["max_nodes"]:
        raise ValueError("The vocabulary does not cover this dataset's node counts.")
    dimension = int(vocabulary["fingerprint_dim"])
    output.parent.mkdir(parents=True, exist_ok=True)
    bounds = [(start, min(start + chunk_size, n_samples)) for start in range(0, n_samples, chunk_size)]
    with TemporaryDirectory(prefix=".fingerprints-", dir=output.parent) as temp:
        staged = Path(temp) / "fingerprints.npy"
        vectors = np.lib.format.open_memmap(
            staged, mode="w+", dtype=np.float32, shape=(n_samples, dimension)
        )
        if workers == 1:
            _init_fingerprint_worker(str(source), str(vocabulary_path))
            results = map(_fingerprint_chunk, bounds)
            pool = None
        else:
            pool = ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_fingerprint_worker,
                initargs=(str(source), str(vocabulary_path)),
            )
            results = pool.map(_fingerprint_chunk, bounds)
        try:
            with tqdm(total=n_samples, desc="Graph fingerprints", unit="graph") as progress:
                for start, batch in results:
                    vectors[start : start + len(batch)] = batch
                    progress.update(len(batch))
        finally:
            if pool is not None:
                pool.shutdown()
        vectors.flush()
        del vectors
        os.replace(staged, output)
    return output


def _select_encoder(dataset_dir: Path, images: np.ndarray) -> Path:
    counts = np.load(dataset_dir / "n_nodes.npy", mmap_mode="r")
    unique_counts = np.unique(counts)
    key = (int(images.shape[1]), int(unique_counts[0])) if len(unique_counts) == 1 else None
    if key in ((128, 32), (128, 64)):
        raise ValueError(
            f"No pretrained image encoder exists for the {key[1]}-node setting. "
            "Use input_image='fingerprint', 'full', or None."
        )
    if key not in ENCODER_ARTIFACTS:
        raise ValueError(
            "Pretrained image encoders require 32x32 images with exactly 8 nodes "
            "or 64x64 images with exactly 16 nodes."
        )
    return ENCODER_ARTIFACTS[key]


def precompute_image_embeddings(
    dataset_dir: str | Path,
    *,
    output: str | Path | None = None,
    encoder_path: str | Path | None = None,
    batch_size: int = 128,
) -> Path:
    """Encode images as 128-value posterior means, using CUDA when available."""
    source = Path(dataset_dir)
    output = Path(output) if output is not None else source / "image_embeddings.npy"
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    images = np.load(source / "images.npy", mmap_mode="r")
    if images.ndim != 3 or images.shape[1] != images.shape[2]:
        raise ValueError("images.npy must have shape (samples, pixels, pixels).")
    selected = Path(encoder_path) if encoder_path is not None else _select_encoder(source, images)
    available = torch.cuda.is_available()
    if not available:
        print("Warning: no CUDA GPU available; computing encoder embeddings on CPU.", file=sys.stderr)
    device = torch.device("cuda" if available else "cpu")
    encoder = load_encoder(selected, device=device)
    if encoder.n_pixels != images.shape[1]:
        raise ValueError("The selected encoder does not match image resolution.")
    output.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(images), encoder.latent_dim)
    with TemporaryDirectory(prefix=".image-embeddings-", dir=output.parent) as temp:
        staged = Path(temp) / "image_embeddings.npy"
        vectors = np.lib.format.open_memmap(staged, mode="w+", dtype=np.float32, shape=shape)
        with torch.inference_mode(), tqdm(total=len(images), desc="Image embeddings", unit="image") as progress:
            for start in range(0, len(images), batch_size):
                stop = min(start + batch_size, len(images))
                batch = torch.from_numpy(np.asarray(images[start:stop], dtype=np.int64)).to(device)
                vectors[start:stop] = encoder(batch).cpu().numpy()
                progress.update(stop - start)
        vectors.flush()
        del vectors
        os.replace(staged, output)
    return output


def precompute_embeddings(
    dataset_dir: str | Path,
    input_image: str | None,
    *,
    fingerprint_workers: int = 4,
    encoder_batch_size: int = 128,
) -> dict[str, Path]:
    """Prepare the arrays needed by ``fingerprint``, ``embedding``, or ``concat``."""
    if input_image not in (None, "fingerprint", "embedding", "concat", "full"):
        raise ValueError(f"Unknown input_image mode: {input_image!r}")
    if input_image in ("embedding", "concat"):
        source = Path(dataset_dir)
        _select_encoder(source, np.load(source / "images.npy", mmap_mode="r"))
    paths = {}
    if input_image in ("fingerprint", "concat"):
        paths["fingerprint"] = precompute_fingerprints(
            dataset_dir, workers=fingerprint_workers
        )
    if input_image in ("embedding", "concat"):
        paths["embedding"] = precompute_image_embeddings(
            dataset_dir, batch_size=encoder_batch_size
        )
    return paths
