"""The four configurations of the shared-cognition experiment, and what they share.

All four read every layer of each other's attention. They differ only in the
layers where activations are mixed:

  A  none
  B  the middle layer (32 of 64, zero-indexed)
  C  every layer
  D  the first half (0-31)

Everything else (base weights, adapter initialisation, data, order, steps,
losses, evaluation) is the same for all four, set by these constants.

Two ways of mixing activations, the same one in training and in the live engine:

  push    each receiving hand moves toward its permitted senders' current states
          (weighted among those senders as the engine weighs them) by
          ``scale`` x its own length
  engine  the engine's own blend (fusion._cross_mix). Measured on the 32B model
          it gives a sender 0 to 0.003 of the weight in layers 16-55, so at one
          middle layer it carries almost nothing.

Strength is a total for the configuration, divided evenly over its layers
(``--per-layer`` makes it a per-layer value instead).
"""
from __future__ import annotations

import torch

from synax.shared_mind.fusion import _cross_mix

CONFIGS = ("A", "B", "C", "D")
LOBES = ("L", "B", "C", "R", "r")
STRENGTH = {"push": 0.10, "engine": 0.35}
RANK = 8
SEED = 0


def layers_of(config: str, n_layers: int) -> tuple[int, ...]:
    return {"A": (), "B": (n_layers // 2,), "C": tuple(range(n_layers)),
            "D": tuple(range(n_layers // 2))}[config]


def scale_of(config: str, n_layers: int, strength: float, per_layer: bool = False) -> float:
    n = len(layers_of(config, n_layers))
    if not n:
        return 0.0
    return strength if per_layer else strength / n


def push_mix(last: torch.Tensor, *, scale: float, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Same signature as fusion._cross_mix: ``last`` [rows, hidden], ``mask`` [rows, rows] with 0 where the
    column row may steer the row (the diagonal is 0). A row nothing may steer comes back unchanged. Fixed
    shapes and no data-dependent branches, so the engine can capture it in a CUDA graph."""
    if mask is None:
        return last
    h = last.float()
    eye = torch.eye(h.shape[0], device=h.device, dtype=torch.bool)
    scores = ((h @ h.T) / (h.shape[-1] ** 0.5) + mask).masked_fill(eye, float("-inf"))
    open_ = torch.isfinite(scores).any(1, keepdim=True)
    weights = torch.where(open_, torch.where(open_, scores, 0.0).softmax(-1), 0.0)
    direction = weights @ h - weights.sum(1, keepdim=True) * h
    length = direction.norm(dim=1, keepdim=True)
    moved = h + scale * h.norm(dim=1, keepdim=True) * direction / length.clamp_min(1e-6)
    return torch.where(open_ & (length > 1e-6), moved, h).to(last.dtype)


MIXES = {"push": push_mix, "engine": _cross_mix}
