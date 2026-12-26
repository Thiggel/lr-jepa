"""Latent dynamics: predict the next state from states and actions."""

from __future__ import annotations

import torch
from torch import nn

from lrjepa.models.layers import RoPETransformerEncoder, mlp


class ActionConditionedPredictor(nn.Module):
    """Markov dynamics: s_{t+1} = s_t + MLP([LN(s_t); a_t])."""

    def __init__(
        self,
        d_state: int,
        d_action: int,
        hidden_mult: int = 4,
        n_hidden_layers: int = 2,
        residual: bool = True,
    ):
        super().__init__()
        self.residual = residual
        self.norm = nn.LayerNorm(d_state)
        dims = [d_state + d_action] + [d_state * hidden_mult] * n_hidden_layers
        self.net = mlp(dims, d_state)

    def forward(self, s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        out = self.net(torch.cat([self.norm(s), a], dim=-1))
        return s + out if self.residual else out


class CausalHistoryPredictor(nn.Module):
    """Causal transformer over the history of states and actions.

    Training uses the observed states. Planning uses :meth:`rollout`, which
    appends every predicted state to the history before predicting the next.

    """

    causal_sequence = True

    def __init__(
        self,
        d_state: int,
        d_action: int,
        n_layers: int = 2,
        n_heads: int = 8,
        ff_mult: int = 4,
        max_steps: int = 64,
        residual: bool = False,
        context_window: int | None = None,
        pos_kind: str = "learned",
    ):
        super().__init__()
        if pos_kind not in {"learned", "rope"}:
            raise ValueError(f"unknown pos_kind: {pos_kind}")
        self.pos_kind = pos_kind
        self.residual = residual
        if context_window is not None and context_window < 1:
            raise ValueError("context_window must be positive or None")
        self.context_window = context_window
        self.inp = nn.Linear(d_state + d_action, d_state)
        if pos_kind == "learned":
            self.pos = nn.Parameter(torch.zeros(1, max_steps, d_state))
            nn.init.normal_(self.pos, std=0.02)
        else:
            self.pos = None
        if pos_kind == "rope":
            self.blocks = RoPETransformerEncoder(
                d_state, n_heads, ff_mult, n_layers, 0.0,
            )
        else:
            layer = nn.TransformerEncoderLayer(
                d_state,
                n_heads,
                d_state * ff_mult,
                dropout=0.0,
                batch_first=True,
                norm_first=True,
                activation="gelu",
            )
            self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_state)
        self.out = nn.Linear(d_state, d_state)

    def _positions(self, length: int) -> torch.Tensor:
        if self.pos is None:
            return 0.0
        if length <= self.pos.shape[1]:
            return self.pos[:, :length]
        return torch.nn.functional.interpolate(
            self.pos.transpose(1, 2),
            size=length,
            mode="linear",
            align_corners=False,
        ).transpose(1, 2)

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        squeeze = states.dim() == 2
        if squeeze:
            states, actions = states.unsqueeze(1), actions.unsqueeze(1)
        length = states.shape[1]
        row = torch.arange(length, device=states.device).unsqueeze(1)
        col = torch.arange(length, device=states.device).unsqueeze(0)
        causal = col > row
        if self.context_window is not None:
            causal = causal | ((row - col) >= self.context_window)
        h = self.inp(torch.cat([states, actions], -1)) + self._positions(length)
        key_padding = None
        if valid is not None and self.context_window is None:
            key_padding = ~valid
            key_padding = key_padding.clone()
            key_padding[key_padding.all(1), 0] = False
        # CUDA attention kernels cap the batch grid at 65535 rows; the JEPA
        # counterfactual batches can exceed that, so run the stack in chunks.
        chunk = 32768
        if h.shape[0] <= chunk:
            enc = self.blocks(h, mask=causal, src_key_padding_mask=key_padding)
        else:
            enc = torch.cat([
                self.blocks(
                    h[i:i + chunk], mask=causal,
                    src_key_padding_mask=(
                        None if key_padding is None else key_padding[i:i + chunk]
                    ),
                ) for i in range(0, h.shape[0], chunk)
            ], 0)
        pred = self.out(self.norm(enc))
        if self.residual:
            pred = states + pred
        return pred[:, 0] if squeeze else pred

    def rollout(
        self,
        start: torch.Tensor,
        codes: torch.Tensor,
        state_history: torch.Tensor | None = None,
        action_history: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Autoregressively predict while retaining an observed prefix.

        ``state_history`` contains ``s_0 ... s_t`` and ``action_history``
        contains ``a_0 ... a_{t-1}``. Each proposed action is appended before
        predicting the next state. Omitting both arguments starts a fresh
        rollout from ``start``.
        """
        n, horizon, _ = codes.shape
        if state_history is None:
            states = start.expand(n, -1).unsqueeze(1)
            actions = codes[:, :0]
        else:
            states = state_history
            actions = (
                codes[:, :0]
                if action_history is None
                else action_history
            )
            if states.shape[0] != n:
                states = states.expand(n, -1, -1)
            if actions.shape[0] != n:
                actions = actions.expand(n, -1, -1)
        predictions = []
        for step in range(horizon):
            actions = torch.cat([actions, codes[:, step:step + 1]], dim=1)
            cur = self.forward(states, actions)[:, -1]
            predictions.append(cur)
            states = torch.cat([states, cur.unsqueeze(1)], dim=1)
        return torch.stack(predictions, 1)
