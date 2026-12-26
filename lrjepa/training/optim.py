"""Schedules and parameter groups."""

from __future__ import annotations

import math


def cosine_warmup(step: int, total: int, warmup: int, floor: float = 0.05) -> float:
    """Learning-rate factor: linear warm-up, then cosine decay to ``floor``."""
    if step < warmup:
        return step / max(warmup, 1)
    t = min((step - warmup) / max(total - warmup, 1), 1.0)
    return floor + 0.5 * (1.0 - floor) * (1.0 + math.cos(math.pi * t))


def ema_momentum(step: int, total: int, start: float, end: float) -> float:
    """Linear schedule of the EMA momentum of the target encoder."""
    return start + (end - start) * min(step / max(total, 1), 1.0)


def parameter_groups(model, lr: float, encoder_lr_mult: float, weight_decay: float):
    """Decay matrices only; the encoder can use its own learning rate."""
    named = [(n, p) for n, p in model.named_parameters()
             if p.requires_grad and not n.startswith("teacher.")]
    groups = []
    for is_encoder, mult in ((False, 1.0), (True, encoder_lr_mult)):
        params = [p for n, p in named if n.startswith("encoder.") == is_encoder]
        for decay in (True, False):
            chosen = [p for p in params if (p.dim() >= 2) == decay]
            if chosen:
                groups.append(dict(params=chosen, base_lr=lr * mult, lr=lr * mult,
                                   weight_decay=weight_decay if decay else 0.0))
    return groups
