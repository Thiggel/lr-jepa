"""Reconstruction of the executed action from consecutive states."""

from __future__ import annotations

import torch
from torch import nn


class ObservedActionDecoder(nn.Module):
    """Decodes the tokens of an action from the state change it caused.

    The learned position queries are conditioned on the difference of the two
    states only. The decoder sees neither state nor the encoding of the action.

    """

    def __init__(
        self,
        d_state: int,
        vocab_size: int,
        max_len: int,
        n_layers: int = 2,
        n_heads: int = 4,
    ):
        super().__init__()
        self.max_len = int(max_len)
        self.queries = nn.Parameter(torch.empty(1, self.max_len, d_state))
        nn.init.normal_(self.queries, std=0.02)
        self.condition = nn.Sequential(
            nn.LayerNorm(d_state), nn.Linear(d_state, d_state)
        )
        layer = nn.TransformerEncoderLayer(
            d_state, n_heads, d_state * 2, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(
            layer, n_layers, norm=nn.LayerNorm(d_state),
            enable_nested_tensor=False,
        )
        self.token_head = nn.Linear(d_state, vocab_size)

    def forward(self, delta: torch.Tensor) -> torch.Tensor:
        shape = delta.shape[:-1]
        flat = delta.reshape(-1, delta.shape[-1])
        queries = self.queries + self.condition(flat).unsqueeze(1)
        logits = self.token_head(self.decoder(queries))
        return logits.reshape(*shape, self.max_len, logits.shape[-1])
