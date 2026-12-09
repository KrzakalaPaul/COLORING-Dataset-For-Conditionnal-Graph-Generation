"""Compare three image-only reconstruction weightings on new data.

Run from the repository root with ``python -m image_vae.compare_weighting``.
The default dataset path is the previous 100k tiny corpus; this script replaces
that corpus with newly generated images using a different generation seed.
Existing training runs are kept in a new run directory.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from data_generation import create_coloring_dataset

ROOT = Path(__file__).resolve().parents[1]
GENERATED_FILES = {
    "images.npy", "adjacency_matrices.npy", "n_nodes.npy", "node_colors.npy",
    "summary.json", "component_areas.npy",
}


def replace_generated_dataset(directory: Path) -> None:
    """Remove only a recognized generated corpus inside this repository's data/."""
    directory = directory.resolve()
    data_root = (ROOT / "data").resolve()
    if not directory.is_relative_to(data_root) or directory == data_root:
        raise ValueError(f"Dataset directory must be below {data_root}: {directory}")
    if directory.exists():
        if not directory.is_dir():
            raise ValueError(f"Dataset path is not a directory: {directory}")
        contents = {path.name for path in directory.iterdir()}
        if contents and ("summary.json" not in contents or contents - GENERATED_FILES):
            raise ValueError(f"Refusing to replace an unrecognized dataset directory: {directory}")
        shutil.rmtree(directory)


def train(*args: str) -> None:
    command = [sys.executable, "-m", "image_vae.train", *args]
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=Path("data/vae_32_8_100k_seed2028"))
    parser.add_argument("--run-dir", type=Path, default=Path("runs/vae_32_8_weight_comparison_seed3031"))
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--generation-seed", type=int, default=3031)
    parser.add_argument("--generation-workers", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--accelerator", choices=("gpu", "cpu", "auto"), default="gpu")
    parser.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="disabled")
    args = parser.parse_args(argv)
    if args.samples < 3:
        parser.error("--samples must be at least 3")
    if args.generation_seed == 2028:
        parser.error("Use a new --generation-seed, different from the previous corpus seed 2028.")
    if args.generation_workers < 1 or args.num_workers < 0:
        parser.error("Worker counts must be nonnegative; generation needs at least one worker.")

    dataset_dir = args.dataset_dir.resolve()
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        parser.error(f"Run directory already exists: {run_dir}. Choose a fresh --run-dir.")
    replace_generated_dataset(dataset_dir)
    print(f"Generating {args.samples:,} new images in {dataset_dir}", flush=True)
    create_coloring_dataset(
        dataset_dir,
        n_samples=args.samples,
        n_pixels=32,
        n_nodes_min=8,
        n_nodes_max=8,
        n_colors=4,
        n_workers=args.generation_workers,
        seed=args.generation_seed,
    )

    common = [
        "--preset", "tiny", "--dataset-dir", str(dataset_dir),
        "--batch-size", "128", "--base-channels", "32", "--latent-dim", "128",
        "--kl-weight", "0.000001",
        "--num-workers", str(args.num_workers), "--accelerator", args.accelerator,
        "--wandb-mode", args.wandb_mode, "--seed", "1234",
    ]
    from .evaluate import main as evaluate

    results = {}
    for name, weighting, boundary_weight in (
        ("global_color", ("--color-balance-power", "0.5"), 2),
        ("local_component", ("--component-balance-power", "0.5"), 2),
        ("global_color_no_boundary", ("--color-balance-power", "0.5"), 1),
    ):
        variant_dir = run_dir / name
        train(
            *common, "--run-dir", str(variant_dir),
            "--epochs", "120", "--learning-rate", "0.001",
            "--min-learning-rate", "0.000001", "--scheduler-steps", "75000",
            "--boundary-weight", str(boundary_weight),
            *weighting,
        )
        checkpoint = variant_dir / "checkpoints" / "best.ckpt"
        results[name] = {
            "checkpoint": str(checkpoint),
            "boundary_weight": boundary_weight,
            "color_balance_power": 0.5 if weighting[0] == "--color-balance-power" else 0.0,
            "component_balance_power": 0.5 if weighting[0] == "--component-balance-power" else 0.0,
        }
        for split in ("val", "test"):
            print(f"\n{name}: {split} split", flush=True)
            results[name][split] = evaluate([
                "--checkpoint", str(checkpoint), "--dataset-dir", str(dataset_dir),
                "--split", split, "--n-samples", "0", "--batch-size", "32",
                "--seed", "1234",
            ])

    run_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset_dir": str(dataset_dir),
        "samples": args.samples,
        "generation_seed": args.generation_seed,
        "split_seed": 1234,
        "variants": results,
    }
    output = run_dir / "comparison.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\nExact graph recovery (full held-out splits):", flush=True)
    for name, scores in results.items():
        print(f"  {name}: val={scores['val']['exact_graph_fraction']:.1%}, "
              f"test={scores['test']['exact_graph_fraction']:.1%}")
    print(f"Full results: {output}")


if __name__ == "__main__":
    main()
