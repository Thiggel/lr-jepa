"""Exponential moving average copy of an encoder."""

from __future__ import annotations

import copy

import torch
from torch import nn


class EMATeacher(nn.Module):
    """Copy of ``online`` that is updated by averaging and never by gradients."""

    def __init__(self, online: nn.Module):
        super().__init__()
        self.module = copy.deepcopy(online)
        self.module.requires_grad_(False)
        self.train(False)

    def train(self, mode: bool = True):
        super().train(False)
        self.module.eval()
        return self

    @torch.no_grad()
    def update(self, online: nn.Module, momentum: float) -> None:
        """Move the copy towards ``online``. ``momentum = 0`` copies it exactly."""
        for pt, po in zip(self.module.parameters(), online.parameters()):
            pt.lerp_(po, 1.0 - momentum)
        for bt, bo in zip(self.module.buffers(), online.buffers()):
            bt.copy_(bo)
        self.module.eval()

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)
