"""Detailed COLORING-to-DeFoG demo with raw image or graph-only export.

Edit the options below, then run ``python demo_defog.py``. To use pretrained
embeddings or graph fingerprints, see ``demo_defog_simplified.py`` instead.
"""

from __future__ import annotations

from pathlib import Path

from defog_demo_pipeline import run_demo


# Dataset creation options.
SOURCE = Path("data/coloring_defog_demo")
OUTPUT = Path("data/coloring_defog_demo_pt")
N_SAMPLES = 1_000
N_PIXELS = 64
N_NODES_MIN = 16
N_NODES_MAX = 16
N_COLORS = 4
N_WORKERS = None  # None selects the generator's default worker count.
SEED = 1234
N_PREVIEW_SAMPLES = 20  # Set to 0 to skip preview plotting.

# Split and export options.
USE_WL_SPLIT = True  # False passes folds=None for a seeded random split.
TRAIN_FRACTION, VALID_FRACTION, TEST_FRACTION = 0.9, 0.05, 0.05
N_MAX_WL_TEST = 10
INCLUDE_IMAGE = False  # True stores the original image; False omits image.
DELETE_SOURCE = False  # True removes known source files after validation.


def main(include_image: bool = INCLUDE_IMAGE) -> dict[str, Path]:
    """Generate samples, preview them, split, and export DeFoG-style files."""
    return run_demo(
        SOURCE, OUTPUT,
        n_samples=N_SAMPLES, n_pixels=N_PIXELS,
        n_nodes_min=N_NODES_MIN, n_nodes_max=N_NODES_MAX,
        n_colors=N_COLORS, n_workers=N_WORKERS, seed=SEED,
        n_preview_samples=N_PREVIEW_SAMPLES,
        use_wl_split=USE_WL_SPLIT,
        train_fraction=TRAIN_FRACTION,
        valid_fraction=VALID_FRACTION,
        test_fraction=TEST_FRACTION,
        n_max_wl_test=N_MAX_WL_TEST,
        input_image="full" if include_image else None,
        delete_source=DELETE_SOURCE,
    )


if __name__ == "__main__":
    main()
