"""Fixed, collision-free colored graphlet fingerprints for 8/16/32/64 nodes.

The vocabulary enumerates every connected, properly 4-colored induced graph
on 2, 3, or 4 vertices, modulo vertex order. It is generated from the graph
rules rather than fitted to a dataset, so its coordinates are stable across
splits. Each setting has its own vocabulary and degree-histogram size.
"""

from __future__ import annotations

import json
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb
from pathlib import Path

import numpy as np


N_COLORS = 4
N_SMALL_MOTIFS = 204
_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts" / "coloring_embeddings"
VOCABULARIES = {
    nodes: _ARTIFACT_DIR / f"vocabulary_{nodes}.json" for nodes in (8, 16, 32, 64)
}
DEFAULT_VOCABULARY = VOCABULARIES[16]
_PAIRS = {k: tuple(combinations(range(k), 2)) for k in (2, 3, 4)}
_PERMUTATIONS = {k: tuple(permutations(range(k))) for k in (2, 3, 4)}
_COMBINATIONS: dict[tuple[int, int], np.ndarray] = {}


def _connected(k: int, edge_mask: int) -> bool:
    seen = {0}
    while True:
        expanded = seen | {
            vertex
            for bit, (first, second) in enumerate(_PAIRS[k])
            if edge_mask & (1 << bit)
            for vertex, neighbor in ((first, second), (second, first))
            if neighbor in seen
        }
        if expanded == seen:
            return len(seen) == k
        seen = expanded


def _proper(k: int, edge_mask: int, colors: tuple[int, ...]) -> bool:
    return all(
        colors[first] != colors[second]
        for bit, (first, second) in enumerate(_PAIRS[k])
        if edge_mask & (1 << bit)
    )


def _color_code(colors: tuple[int, ...]) -> int:
    return sum(int(color) << (2 * index) for index, color in enumerate(colors))


def _decode_colors(k: int, code: int) -> tuple[int, ...]:
    return tuple((code >> (2 * index)) & 3 for index in range(k))


@lru_cache(maxsize=None)
def _canonical(k: int, edge_mask: int, color_code: int) -> tuple[int, tuple[int, ...], int]:
    """Return the least vertex-order encoding of one colored induced motif."""
    colors = _decode_colors(k, color_code)
    edges = {
        pair for bit, pair in enumerate(_PAIRS[k]) if edge_mask & (1 << bit)
    }
    best = min(
        (
            tuple(colors[order[index]] for index in range(k)),
            sum(
                int(tuple(sorted((order[first], order[second]))) in edges) << bit
                for bit, (first, second) in enumerate(_PAIRS[k])
            ),
        )
        for order in _PERMUTATIONS[k]
    )
    return k, best[0], best[1]


def generate_vocabulary(max_nodes: int = 16) -> dict:
    """Enumerate one setting's complete motifs independently of any corpus."""
    if max_nodes not in VOCABULARIES:
        raise ValueError("max_nodes must be 8, 16, 32, or 64.")
    max_motif_size = 3 if max_nodes == 64 else 4
    motifs = []
    for k in range(2, max_motif_size + 1):
        canonical = set()
        for edge_mask in range(1, 1 << len(_PAIRS[k])):
            if not _connected(k, edge_mask):
                continue
            for colors in product(range(N_COLORS), repeat=k):
                if _proper(k, edge_mask, colors):
                    canonical.add(_canonical(k, edge_mask, _color_code(colors)))
        motifs.extend(sorted(canonical))
    expected = 34 if max_nodes == 64 else N_SMALL_MOTIFS
    if len(motifs) != expected:
        raise AssertionError(f"Expected {expected} motifs, found {len(motifs)}.")
    return {
        "format_version": 1,
        "n_colors": N_COLORS,
        "max_nodes": max_nodes,
        "max_motif_size": max_motif_size,
        "fingerprint_dim": len(motifs) + N_COLORS * max_nodes + N_COLORS + 2,
        "motifs": [
            {"k": k, "colors": list(colors), "edge_mask": mask}
            for k, colors, mask in motifs
        ],
        "feature_order": [
            f"motif_frequencies_2_to_{max_motif_size}",
            f"color_by_degree_frequencies_4x{max_nodes}",
            "color_frequencies_4",
            f"node_count_over_{max_nodes}",
            "edge_count_over_planar_maximum",
        ],
    }


def load_vocabulary(path: str | Path = DEFAULT_VOCABULARY) -> dict:
    """Load and validate a tracked, fixed vocabulary."""
    with Path(path).open(encoding="utf-8") as file:
        vocabulary = json.load(file)
    if (
        vocabulary.get("format_version") != 1
        or vocabulary.get("n_colors") != N_COLORS
        or vocabulary.get("max_nodes") not in VOCABULARIES
        or vocabulary.get("max_motif_size") not in (3, 4)
        or vocabulary.get("fingerprint_dim") != (
            len(vocabulary.get("motifs", []))
            + N_COLORS * vocabulary.get("max_nodes", 0) + N_COLORS + 2
        )
    ):
        raise ValueError(f"Unsupported motif vocabulary: {path}")
    return vocabulary


class GraphFingerprint:
    """Compute exact fixed-vocabulary graphlet frequencies for one setting."""

    def __init__(self, vocabulary_path: str | Path = DEFAULT_VOCABULARY):
        vocabulary = load_vocabulary(vocabulary_path)
        self.max_nodes = int(vocabulary["max_nodes"])
        self.max_motif_size = int(vocabulary["max_motif_size"])
        self.n_motifs = len(vocabulary["motifs"])
        self.dimension = int(vocabulary["fingerprint_dim"])
        key_to_id = {
            (item["k"], tuple(item["colors"]), item["edge_mask"]): index
            for index, item in enumerate(vocabulary["motifs"])
        }
        if len(key_to_id) != self.n_motifs:
            raise ValueError("The motif vocabulary contains duplicate entries.")
        self.lookups = {}
        for k in range(2, self.max_motif_size + 1):
            table = np.full((1 << len(_PAIRS[k]), N_COLORS**k), -1, dtype=np.int16)
            for edge_mask in range(1, table.shape[0]):
                if not _connected(k, edge_mask):
                    continue
                for color_code in range(table.shape[1]):
                    colors = _decode_colors(k, color_code)
                    if _proper(k, edge_mask, colors):
                        table[edge_mask, color_code] = key_to_id[
                            _canonical(k, edge_mask, color_code)
                        ]
            self.lookups[k] = table

    def __call__(self, adjacency: np.ndarray, colors: np.ndarray) -> np.ndarray:
        """Return a permutation-invariant float32 vector for this setting."""
        adjacency = np.asarray(adjacency, dtype=bool)
        colors = np.asarray(colors, dtype=np.int64)
        n = len(colors)
        if not 1 <= n <= self.max_nodes or adjacency.shape != (n, n):
            raise ValueError(f"Expected an unpadded graph with 1 to {self.max_nodes} nodes.")
        if np.any(colors < 0) or np.any(colors >= N_COLORS):
            raise ValueError("Node colors must be integers in 0..3.")
        if not np.array_equal(adjacency, adjacency.T) or np.any(np.diag(adjacency)):
            raise ValueError("Adjacency must be symmetric with no self loops.")
        first, second = np.nonzero(np.triu(adjacency, 1))
        if np.any(colors[first] == colors[second]):
            raise ValueError("Adjacent nodes must have different colors.")
        vector = np.zeros(self.dimension, dtype=np.float32)
        for k in range(2, self.max_motif_size + 1):
            if n < k:
                continue
            key = (n, k)
            if key not in _COMBINATIONS:
                _COMBINATIONS[key] = np.asarray(list(combinations(range(n), k)), dtype=np.intp)
            vertices = _COMBINATIONS[key]
            color_code = np.zeros(len(vertices), dtype=np.intp)
            edge_mask = np.zeros(len(vertices), dtype=np.intp)
            for index in range(k):
                color_code |= colors[vertices[:, index]] << (2 * index)
            for bit, (first, second) in enumerate(_PAIRS[k]):
                edge_mask |= adjacency[
                    vertices[:, first], vertices[:, second]
                ].astype(np.intp) << bit
            motif_ids = self.lookups[k][edge_mask, color_code]
            valid = motif_ids[motif_ids >= 0]
            vector[:self.n_motifs] += np.bincount(
                valid, minlength=self.n_motifs
            ).astype(np.float32) / comb(n, k)
        degree = adjacency.sum(axis=1).astype(np.intp)
        start = self.n_motifs
        width = N_COLORS * self.max_nodes
        vector[start : start + width] = np.bincount(
            colors * self.max_nodes + degree, minlength=width
        ) / n
        start += width
        vector[start : start + 4] = np.bincount(colors, minlength=4) / n
        vector[-2] = n / self.max_nodes
        vector[-1] = np.count_nonzero(np.triu(adjacency, 1)) / max(1, 3 * n - 6)
        return vector
