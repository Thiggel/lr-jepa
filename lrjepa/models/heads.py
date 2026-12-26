"""Energy heads that rank states during planning."""

from __future__ import annotations

import torch
from torch import nn

from lrjepa.models.layers import mlp


class GoalHead(nn.Module):
    """Predicts the state of the solved problem from the state of the prompt."""

    def __init__(self, d_state: int, hidden_mult: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_state),
            mlp([d_state, d_state * hidden_mult], d_state),
        )

    def forward(self, initial: torch.Tensor) -> torch.Tensor:
        return self.net(initial)


class QuasimetricEnergyHead(nn.Module):
    """Energy as a learned quasimetric distance to a predicted goal.

        E(endpoint, initial) = d_q(endpoint, G(initial))
        d_q(x, y) = ||phi(x) - phi(y)||_2 + max_i relu(psi(y)_i - psi(x)_i)

    ``G`` is a :class:`GoalHead` and ``d_q`` a metric residual network (Liu et
    al., 2023), which is non-negative and satisfies the triangle inequality.
    ``root`` and ``horizon`` are accepted so that both energy heads have the same
    signature, and they are ignored.

    """

    def __init__(
        self, d_state: int, hidden_mult: int = 2, proj_dim: int | None = None
    ):
        super().__init__()
        p = proj_dim or d_state
        self.goal = GoalHead(d_state, hidden_mult)
        self.phi = nn.Sequential(
            nn.LayerNorm(d_state), mlp([d_state, d_state * hidden_mult], p)
        )
        self.psi = nn.Sequential(
            nn.LayerNorm(d_state), mlp([d_state, d_state * hidden_mult], p)
        )
        # signature compatibility with HorizonEnergyHead
        self.use_horizon = False

    def forward(
        self,
        root: torch.Tensor,
        endpoint: torch.Tensor,
        initial: torch.Tensor,
        horizon: torch.Tensor | float | int = 1,
    ) -> torch.Tensor:
        while initial.dim() < endpoint.dim():
            initial = initial.unsqueeze(-2)
        initial = initial.expand_as(endpoint)
        g = self.goal(initial)
        sym = (self.phi(endpoint) - self.phi(g)).norm(dim=-1)
        asym = torch.relu(self.psi(g) - self.psi(endpoint)).max(dim=-1).values
        return sym + asym


class HorizonEnergyHead(nn.Module):
    """Energy (lower is better) of a state reached from one decision state.

    ``root`` is the decision state, shared by all candidates compared at one
    decision, and ``endpoint`` is the state reached after some number of actions.
    The number of actions can be given as an additional scalar input.

    """

    def __init__(
        self, d_state: int, hidden_mult: int = 2, use_horizon: bool = True
    ):
        super().__init__()
        width = 3 * d_state + 1
        self.use_horizon = use_horizon
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            mlp([width, d_state * hidden_mult], 1),
        )

    def forward(
        self,
        root: torch.Tensor,
        endpoint: torch.Tensor,
        initial: torch.Tensor,
        horizon: torch.Tensor | float | int,
    ) -> torch.Tensor:
        while initial.dim() < root.dim():
            initial = initial.unsqueeze(-2)
        initial = initial.expand_as(root)
        horizon = torch.as_tensor(
            horizon, dtype=root.dtype, device=root.device
        )
        while horizon.dim() < root.dim() - 1:
            horizon = horizon.unsqueeze(-1)
        horizon = horizon.expand(root.shape[:-1]).unsqueeze(-1)
        # log1p keeps depths 1--16 on a modest, monotone numerical scale.
        horizon = torch.log1p(horizon) / 4.0
        if not self.use_horizon:
            # Horizon-blind control: one shared Energy for every depth.
            horizon = torch.zeros_like(horizon)
        return self.net(
            torch.cat([root, endpoint, initial, horizon], dim=-1)
        ).squeeze(-1)
