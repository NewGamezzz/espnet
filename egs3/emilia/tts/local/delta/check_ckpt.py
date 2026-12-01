"""Say what a checkpoint holds before a job spends GPU time on it.

Inference loads the EMA weights (``ema_model_state_dict``) and falls back to
the raw weights without a word when they are absent. This prints the
optimizer step, the epoch and the EMA step of a checkpoint, and fails when
the EMA weights are missing or lag the optimizer step by more than
``MAX_EMA_LAG`` of it.

Usage: python local/delta/check_ckpt.py <checkpoint>
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

MAX_EMA_LAG = 0.01


def describe(path: str | Path) -> dict:
    """Return ``global_step``, ``epoch`` and ``ema_step`` of a checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    ema = ckpt.get("ema_model_state_dict")
    ema_step = None
    if ema is not None and "step" in ema:
        ema_step = int(ema["step"])
    return {
        "global_step": ckpt.get("global_step"),
        "epoch": ckpt.get("epoch"),
        "ema_step": ema_step,
        "has_ema": ema is not None,
    }


if __name__ == "__main__":
    info = describe(sys.argv[1])
    print(
        f"checkpoint {sys.argv[1]}: global_step {info['global_step']} "
        f"epoch {info['epoch']} ema_step {info['ema_step']}"
    )
    if not info["has_ema"] or info["ema_step"] is None:
        print("no EMA weights in this checkpoint", file=sys.stderr)
        sys.exit(1)
    step = info["global_step"] or 0
    if step - info["ema_step"] > MAX_EMA_LAG * step:
        print(
            f"EMA weights are at step {info['ema_step']}, the optimizer at {step}",
            file=sys.stderr,
        )
        sys.exit(1)
