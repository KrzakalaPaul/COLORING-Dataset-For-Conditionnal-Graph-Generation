"""Create COLORING data, split it, and export DeFoG-compatible .pt files.

Run in an environment with torch and torch_geometric installed:
    python demo_defog.py

Edit the options below before running. Set USE_WL_SPLIT=False to pass
``folds=None`` explicitly and let the converter make a seeded random split.
"""

from pathlib import Path

from data_generation import create_coloring_dataset
from defog_conversion import convert_to_defog_pt
from splitting import create_wl_split


# Dataset creation options. The small defaults make this demo quick to run.
SOURCE = Path("data/coloring_defog_demo")
OUTPUT = Path("data/coloring_defog_demo_pt")
N_SAMPLES = 1_000
N_PIXELS = 32
N_NODES_MIN = 4
N_NODES_MAX = 10
N_COLORS = 4
N_WORKERS = None  # None selects the generator's default worker count.
SEED = 1234

# Split and export options.
USE_WL_SPLIT = True
TRAIN_FRACTION, VALID_FRACTION, TEST_FRACTION = 0.9, 0.05, 0.05
N_MAX_WL_TEST = 10
INCLUDE_IMAGE = True  # False exports graphs without their paired images.
DELETE_SOURCE = False  # True removes known NumPy source files after validation.


def main() -> None:
    # 1. Write images, adjacency matrices, node colors, and node counts.
    create_coloring_dataset(
        SOURCE,
        n_samples=N_SAMPLES,
        n_pixels=N_PIXELS,
        n_nodes_min=N_NODES_MIN,
        n_nodes_max=N_NODES_MAX,
        n_colors=N_COLORS,
        n_workers=N_WORKERS,
        seed=SEED,
    )

    # 2. Use WL-aware folds, or explicitly choose random folds in step 3.
    folds = SOURCE / "folds.csv" if USE_WL_SPLIT else None
    if folds is not None:
        create_wl_split(
            SOURCE,
            folds,
            train_fraction=TRAIN_FRACTION,
            valid_fraction=VALID_FRACTION,
            test_fraction=TEST_FRACTION,
            n_max_wl_test=N_MAX_WL_TEST,
            seed=SEED,
        )

    # 3. Write train.pt, val.pt, and test.pt. Source deletion is last.
    paths = convert_to_defog_pt(
        SOURCE,
        OUTPUT,
        folds=folds,
        include_image=INCLUDE_IMAGE,
        delete_source=DELETE_SOURCE,
        train_fraction=TRAIN_FRACTION,
        valid_fraction=VALID_FRACTION,
        test_fraction=TEST_FRACTION,
        seed=SEED,
    )
    for fold, path in paths.items():
        print(f"{fold}: {path}")


if __name__ == "__main__":
    main()
