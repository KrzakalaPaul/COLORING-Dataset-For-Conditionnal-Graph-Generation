"""Three-option COLORING-to-DeFoG demo for the 8/16/32/64-node settings.

Edit SETTING, N_GRAPHS, and INPUT_TYPE below, then run
``python demo_defog_simplified.py``. All other generation and split options
use the defaults from ``defog_demo_pipeline.run_demo``.
"""

from __future__ import annotations

from pathlib import Path

import torch

from defog_demo_pipeline import run_demo


SETTING = 32  # 8 -> 32x32; 16 -> 64x64; 32/64 -> 128x128.
N_GRAPHS = 1_000
INPUT_TYPE = "fingerprint"  # None, "fingerprint", "embedding", "concat", "full".


def main(
    setting: int = SETTING,
    n_graphs: int = N_GRAPHS,
    input_type: str | None = INPUT_TYPE,
) -> dict[str, Path]:
    """Generate one fixed-node setting and export three DeFoG-style folds."""
    pixels = {8: 32, 16: 64, 32: 128, 64: 128}.get(setting)
    if pixels is None:
        raise ValueError("SETTING must be 8, 16, 32, or 64.")
    if n_graphs < 3:
        raise ValueError("N_GRAPHS must be at least three.")
    if setting in (32, 64) and input_type in ("embedding", "concat"):
        raise ValueError(
            f"No pretrained image encoder exists for the {setting}-node setting. "
            "Choose fingerprint, full, or None."
        )
    source = Path(f"data/coloring_defog_{setting}nodes_{n_graphs}")
    output = Path(f"data/coloring_defog_{setting}nodes_{n_graphs}_pt")
    print(
        f"Setting: {setting} nodes | {n_graphs:,} graphs | "
        f"images: {pixels}x{pixels} pixels | input: {input_type or 'none'}",
        flush=True,
    )
    paths = run_demo(
        source, output, n_samples=n_graphs, n_pixels=pixels,
        n_nodes_min=setting, n_nodes_max=setting,
        input_image=input_type,
    )
    if not paths:
        return paths
    total = 0
    print("\nExported folds:")
    for fold, path in paths.items():
        data, _ = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        count = int(data.n_nodes.numel())
        total += count
        graph_label = "graph" if count == 1 else "graphs"
        if "image" in data:
            kind = "image" if input_type == "full" else "embedding"
            print(f"  {fold}: {count:,} {graph_label}; {kind} shape {tuple(data.image.shape)}")
        else:
            print(f"  {fold}: {count:,} {graph_label}; no image field")
        del data
    print(f"  total: {total:,} graphs")
    return paths


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(f"Error: {error}") from None
