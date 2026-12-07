"""Image reconstruction metrics; graph checks are evaluation-only."""

from __future__ import annotations

import numpy as np
import torch


def boundary_mask(image_ids: torch.Tensor) -> torch.Tensor:
    """Mark both sides of each horizontal or vertical color boundary."""
    mask = torch.zeros_like(image_ids, dtype=torch.bool)
    vertical = image_ids[:, 1:, :] != image_ids[:, :-1, :]
    horizontal = image_ids[:, :, 1:] != image_ids[:, :, :-1]
    mask[:, 1:, :] |= vertical
    mask[:, :-1, :] |= vertical
    mask[:, :, 1:] |= horizontal
    mask[:, :, :-1] |= horizontal
    return mask


def pixel_accuracies(logits: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return overall and boundary pixel accuracy for categorical logits."""
    correct = logits.argmax(dim=1) == target
    boundaries = boundary_mask(target)
    overall = correct.float().mean()
    boundary = correct[boundaries].float().mean() if boundaries.any() else overall
    return overall, boundary


def graph_recovery(original: np.ndarray, reconstructed: np.ndarray) -> tuple[int, int]:
    """Return node-count error and exact graph match, without training on graphs."""
    from metrics import is_same
    from utils import get_graph

    target = get_graph(original, return_node_pos=False)
    prediction = get_graph(reconstructed, return_node_pos=False)
    node_error = abs(len(target.node_colors) - len(prediction.node_colors))
    return node_error, is_same(prediction, target)
