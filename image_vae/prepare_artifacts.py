"""Extract the selected 8- and 16-node posterior-mean encoders for distribution.

Run from the repository root with ``python -m image_vae.prepare_artifacts``.
Only the convolutional encoder and mean head are saved; optimizer, decoder,
and log-variance head are unnecessary for deterministic image embeddings.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .encoder import MeanImageEncoder, load_encoder


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / "coloring_embeddings"
SELECTED = {
    8: ROOT / "runs" / "vae_32_8_100k_hpo_w32_colorbalance05_final20" / "checkpoints" / "best.ckpt",
    16: ROOT / "runs" / "vae_overnight_small_large" / "small" / "wider" / "checkpoints" / "best.ckpt",
}


def export_encoder(checkpoint: str | Path, output: str | Path, expected_nodes: int) -> Path:
    """Write a compact encoder artifact from a trusted local Lightning checkpoint."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hparams = payload["hyper_parameters"]
    config = {
        name: int(hparams[name])
        for name in ("n_pixels", "n_colors", "latent_dim", "base_channels")
    }
    model = MeanImageEncoder(**config)
    state = {
        key.removeprefix("vae."): value.cpu()
        for key, value in payload["state_dict"].items()
        if key.startswith(("vae.encoder.", "vae.to_mu."))
    }
    model.load_state_dict(state, strict=True)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "expected_nodes": expected_nodes,
        "config": config,
        "state_dict": state,
    }, output)
    loaded = load_encoder(output)
    if not all(torch.equal(state[key], loaded.state_dict()[key]) for key in state):
        raise RuntimeError(f"Encoder round-trip verification failed: {output}")
    return output


def main() -> None:
    for nodes, checkpoint in SELECTED.items():
        output = export_encoder(checkpoint, ARTIFACT_DIR / f"encoder_{nodes}.pt", nodes)
        print(f"{nodes}-node encoder: {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
