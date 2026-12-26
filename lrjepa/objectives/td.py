"""Temporal-difference objective."""

from __future__ import annotations

import torch

from lrjepa.objectives.base import Objective, masked_mean


class TDValueEnergy(Objective):
    """Temporal-difference training of the energy head on observed traces.

    The energy is the negative value, V(s_t) = -E(s_0, s_t, goal, 1), with the
    encoded terminal state of the trajectory as goal and a reward of -1 per
    step. ``kind`` is ``expectile`` (asymmetric squared error with weight
    ``tau`` on positive errors, used in the paper) or ``tdq`` (squared error).
    """

    def __init__(self, gamma: float = 0.98, kind: str = "expectile", tau: float = 0.9):
        super().__init__()
        if kind not in {"expectile", "tdq"}:
            raise ValueError(f"unknown TD loss: {kind}")
        self.gamma, self.kind, self.tau = float(gamma), kind, float(tau)
        self._model = []  # a list keeps the model out of the submodules

    def bind(self, model) -> None:
        self._model = [model]

    def forward(self, out, batch: dict) -> torch.Tensor:
        model = self._model[0]
        st, st_t = out.step_states, out.step_states_tgt
        mask = out.step_mask.bool()
        B, T, D = st.shape
        idx = mask.float().cumsum(1).argmax(1)  # last valid step
        goal = st_t[torch.arange(B), idx].detach()
        g = goal.unsqueeze(1).expand(-1, T, -1)
        s0 = out.s0.unsqueeze(1).expand(-1, T, -1)
        v = -model.energy(s0, st, g, 1)
        with torch.no_grad():
            v_next_all = -model.energy(s0, st_t, g, 1)
        nxt = torch.cat([v_next_all[:, 1:],
                         torch.zeros(B, 1, device=st.device)], 1)
        is_last = torch.zeros_like(mask)
        is_last[torch.arange(B), idx] = True
        target = -1.0 + self.gamma * nxt * (~is_last).float()
        target = torch.where(is_last, torch.full_like(target, -1.0), target)
        delta = target.detach() - v
        if self.kind == "expectile":
            w = torch.where(delta > 0, self.tau, 1 - self.tau)
            err = w * delta.square()
        else:
            err = delta.square()
        return masked_mean(err, mask.float())
