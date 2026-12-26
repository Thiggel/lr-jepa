"""Sentence-level language model.

An encoder maps every sentence to one latent state, a causal transformer runs
over the sentence states, and a token decoder generates the next action
sentence from the resulting context state. The consequences are observed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from lrjepa.models.layers import RoPETransformerDecoder, TokenTransformer
from lrjepa.models.state_model import DiscourseStateModel


class SentenceLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 256,
        chunk_layers: int = 2,
        chunk_heads: int = 4,
        state_layers: int = 4,
        state_heads: int = 8,
        dec_layers: int = 2,
        dec_heads: int = 4,
        ff_mult: int = 4,
        max_chunk_len: int = 64,
        recurrent: bool = False,
        train_loop_mean: float = 4.0,
        train_loop_max: int = 8,
        eval_loops: int = 4,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.chunk_encoder = TokenTransformer(
            vocab_size, pad_id, d_model, chunk_layers, chunk_heads,
            ff_mult, max_chunk_len, 0.0, pos_kind="rope",
        )
        self.state_model = DiscourseStateModel(
            d_model, state_layers, state_heads, ff_mult, 512, 0.0, recurrent,
            train_loop_mean, 1, train_loop_max, eval_loops, pos_kind="rope",
        )
        self.dec_tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        nn.init.normal_(self.dec_tok.weight, std=0.02)
        self.decoder = RoPETransformerDecoder(
            d_model, dec_heads, ff_mult, dec_layers, 0.0)
        self.dec_head = nn.Linear(d_model, vocab_size, bias=False)
        self.dec_head.weight = self.dec_tok.weight

    def encode_chunks(self, tokens: torch.Tensor) -> torch.Tensor:
        """Sentence tokens [B, C, L] -> sentence states [B, C, D]."""
        B, C, L = tokens.shape
        return self.chunk_encoder(tokens.reshape(B * C, L)).reshape(B, C, -1)

    def contexts(self, batch: dict) -> torch.Tensor:
        """States [B, T, D] from which sentence t of the solution is predicted."""
        prompt = self.encode_chunks(batch["prompt_tokens"])
        steps = self.encode_chunks(batch["step_tokens"])
        initial, states = self.state_model(
            prompt, batch["prompt_mask"], steps, batch["step_mask"])
        return torch.cat([initial.unsqueeze(1), states[:, :-1]], dim=1)

    def decode_ce(self, context: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Mean token cross-entropy [N] of the sentences ``tokens`` [N, L]
        given one context state [N, D] each."""
        start = torch.full_like(tokens[:, :1], self.pad_id)
        inputs = torch.cat([start, tokens[:, :-1]], dim=1)
        hidden = self.decoder(self.dec_tok(inputs), context.unsqueeze(1))
        logits = self.dec_head(hidden)
        ce = F.cross_entropy(
            logits.flatten(0, 1), tokens.flatten(),
            ignore_index=self.pad_id, reduction="none").view_as(tokens)
        return ce.sum(1) / (tokens != self.pad_id).sum(1).clamp(min=1)

    def forward(self, batch: dict) -> torch.Tensor:
        """Mean cross-entropy of the action sentences (``target_mask``)."""
        target = batch["target_mask"]
        return self.decode_ce(self.contexts(batch)[target],
                              batch["step_tokens"][target]).mean()
