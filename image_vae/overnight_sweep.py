"""Resumable overnight image-only VAE sweep for the small and large presets.

Run from the repository root with ``python -m image_vae.overnight_sweep``.
Each preset gets one independently generated corpus. Candidates share its
training/validation/test split, but train independently from epoch 1. Selection
uses validation graph recovery; only the selected model is evaluated on test.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from data_generation import create_coloring_dataset


ROOT = Path(__file__).resolve().parents[1]
GENERATED_FILES = {
    "images.npy", "adjacency_matrices.npy", "node_colors.npy", "n_nodes.npy",
    "summary.json",
}


@dataclass(frozen=True)
class Setting:
    preset: str
    pixels: int
    nodes: int
    samples: int
    batch_size: int
    epochs: int
    generation_seed: int
    baseline_width: int
    wide_width: int

    @property
    def dataset_dir(self) -> Path:
        return ROOT / "data" / (
            f"vae_overnight_{self.pixels}_{self.nodes}_{self.samples}_seed{self.generation_seed}"
        )

    @property
    def scheduler_steps(self) -> int:
        train_samples = self.samples - 2 * max(1, round(self.samples * 0.1))
        return self.epochs * math.ceil(train_samples / self.batch_size)


@dataclass(frozen=True)
class Candidate:
    name: str
    width: int
    kl_weight: float
    boundary_weight: int


def candidates(setting: Setting) -> list[Candidate]:
    """Change one factor at a time around the image-size baseline."""
    width = setting.baseline_width
    return [
        Candidate("baseline", width, 1e-6, 2),
        Candidate("wider", setting.wide_width, 1e-6, 2),
        Candidate("more_kl", width, 1e-5, 2),
        Candidate("no_boundary_boost", width, 1e-6, 1),
    ]


def save_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def ensure_dataset(setting: Setting, workers: int) -> None:
    directory = setting.dataset_dir
    summary_path = directory / "summary.json"
    expected = {
        "n_samples": setting.samples,
        "n_pixels": setting.pixels,
        "n_nodes_min": setting.nodes,
        "n_nodes_max": setting.nodes,
        "n_colors": 4,
        "seed": setting.generation_seed,
    }
    if summary_path.exists():
        with summary_path.open(encoding="utf-8") as file:
            parameters = json.load(file)["parameters"]
        if any(parameters.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Existing corpus does not match the sweep: {directory}")
        images = np.load(directory / "images.npy", mmap_mode="r")
        if images.shape != (setting.samples, setting.pixels, setting.pixels):
            raise ValueError(f"Existing image array has the wrong shape: {directory}")
        print(f"Reusing completed corpus: {directory}", flush=True)
        return
    if directory.exists():
        contents = {entry.name for entry in directory.iterdir()}
        if contents - GENERATED_FILES:
            raise ValueError(f"Refusing to replace unrecognized partial corpus: {directory}")
        shutil.rmtree(directory)
    print(f"Generating {setting.samples:,} {setting.pixels}x{setting.pixels} images", flush=True)
    create_coloring_dataset(
        directory,
        n_samples=setting.samples,
        n_pixels=setting.pixels,
        n_nodes_min=setting.nodes,
        n_nodes_max=setting.nodes,
        n_colors=4,
        n_workers=workers,
        seed=setting.generation_seed,
    )


def run_candidate(
    setting: Setting, candidate: Candidate, run_root: Path,
    accelerator: str, workers: int, wandb_mode: str,
) -> dict:
    run_dir = run_root / setting.preset / candidate.name
    checkpoint = run_dir / "checkpoints" / "best.ckpt"
    done_path = run_dir / "training_done.json"
    scores_path = run_dir / "validation.json"
    if not done_path.exists():
        command = [
            sys.executable, "-m", "image_vae.train",
            "--preset", setting.preset,
            "--dataset-dir", str(setting.dataset_dir),
            "--run-dir", str(run_dir),
            "--epochs", str(setting.epochs),
            "--batch-size", str(setting.batch_size),
            "--base-channels", str(candidate.width),
            "--latent-dim", "128",
            "--kl-weight", str(candidate.kl_weight),
            "--boundary-weight", str(candidate.boundary_weight),
            "--color-balance-power", "0.5",
            "--learning-rate", "0.001",
            "--min-learning-rate", "0.000001",
            "--scheduler-steps", str(setting.scheduler_steps),
            "--num-workers", str(workers),
            "--seed", "1234",
            "--accelerator", accelerator,
            "--wandb-mode", wandb_mode,
            "--wandb-name", f"overnight_{setting.preset}_{candidate.name}",
        ]
        last_checkpoint = run_dir / "checkpoints" / "last.ckpt"
        if last_checkpoint.exists():
            command.extend(("--resume-checkpoint", str(last_checkpoint)))
            print(f"Resuming {setting.preset}/{candidate.name}", flush=True)
        else:
            print(f"Training {setting.preset}/{candidate.name}", flush=True)
        subprocess.run(command, cwd=ROOT, check=True)
        if not checkpoint.exists():
            raise RuntimeError(f"Training finished without a best checkpoint: {run_dir}")
        save_json(done_path, {"checkpoint": str(checkpoint)})
    else:
        print(f"Skipping completed training: {setting.preset}/{candidate.name}", flush=True)
    if not scores_path.exists():
        from .evaluate import main as evaluate

        print(f"Evaluating validation graphs: {setting.preset}/{candidate.name}", flush=True)
        scores = evaluate([
            "--checkpoint", str(checkpoint),
            "--dataset-dir", str(setting.dataset_dir),
            "--split", "val", "--n-samples", "2000",
            "--batch-size", "32", "--seed", "1234",
        ])
        save_json(scores_path, scores)
    else:
        scores = json.loads(scores_path.read_text(encoding="utf-8"))
    return {
        "candidate": asdict(candidate),
        "checkpoint": str(checkpoint),
        "validation_2000": scores,
    }


def selection_key(result: dict) -> tuple[float, float, float, float]:
    """Use topology first; boundary/pixel accuracy resolve zero-score ties."""
    scores = result["validation_2000"]
    return (
        scores["exact_graph_fraction"],
        -scores["mean_node_count_error"],
        scores["boundary_accuracy"],
        scores["pixel_accuracy"],
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("runs/vae_overnight_small_large"))
    parser.add_argument("--presets", nargs="+", choices=("small", "large"), default=["small", "large"])
    parser.add_argument("--small-samples", type=int, default=100_000)
    parser.add_argument("--large-samples", type=int, default=40_000)
    parser.add_argument("--small-epochs", type=int, default=100)
    parser.add_argument("--large-epochs", type=int, default=80)
    parser.add_argument("--generation-workers", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--accelerator", choices=("gpu", "cpu", "auto"), default="gpu")
    parser.add_argument("--wandb-mode", choices=("disabled", "offline", "online"), default="offline")
    args = parser.parse_args(argv)
    if min(args.small_samples, args.large_samples) < 3:
        parser.error("Sample counts must be at least three.")
    if min(args.small_epochs, args.large_epochs, args.generation_workers) < 1:
        parser.error("Epoch and generation-worker counts must be positive.")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative.")
    if len(set(args.presets)) != len(args.presets):
        parser.error("Do not repeat a preset.")

    settings = {
        "small": Setting("small", 64, 16, args.small_samples, 128, args.small_epochs, 31064, 32, 48),
        "large": Setting("large", 128, 64, args.large_samples, 64, args.large_epochs, 31128, 24, 32),
    }
    run_root = args.run_root.resolve()
    plan = {
        "settings": {name: asdict(settings[name]) for name in args.presets},
        "candidates": {name: [asdict(c) for c in candidates(settings[name])] for name in args.presets},
        "split_seed": 1234,
        "color_balance_power": 0.5,
    }
    plan_path = run_root / "plan.json"
    if plan_path.exists():
        if json.loads(plan_path.read_text(encoding="utf-8")) != plan:
            parser.error(f"Existing run has a different plan: {run_root}. Choose a new --run-root.")
    else:
        save_json(plan_path, plan)

    results: dict[str, dict] = {}
    # Interleave presets so both receive a baseline before the wider/KL tests.
    for candidate_index in range(4):
        for preset in args.presets:
            setting = settings[preset]
            ensure_dataset(setting, args.generation_workers)
            candidate = candidates(setting)[candidate_index]
            result = run_candidate(
                setting, candidate, run_root, args.accelerator,
                args.num_workers, args.wandb_mode,
            )
            results.setdefault(preset, {})[candidate.name] = result
            save_json(run_root / "validation_summary.json", results)

    from .evaluate import main as evaluate

    for preset in args.presets:
        setting = settings[preset]
        selected_name, selected = max(results[preset].items(), key=lambda item: selection_key(item[1]))
        print(f"Selected {preset}/{selected_name} by validation graph recovery", flush=True)
        selected["full_validation"] = evaluate([
            "--checkpoint", selected["checkpoint"],
            "--dataset-dir", str(setting.dataset_dir),
            "--split", "val", "--n-samples", "0", "--batch-size", "32",
        ])
        selected["test"] = evaluate([
            "--checkpoint", selected["checkpoint"],
            "--dataset-dir", str(setting.dataset_dir),
            "--split", "test", "--n-samples", "0", "--batch-size", "32",
        ])
        results[preset]["selected"] = selected_name
        save_json(run_root / "results.json", results)
    print(f"\nComplete results: {run_root / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
