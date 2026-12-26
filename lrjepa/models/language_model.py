"""Decoder-only transformer language model (token level, teacher forced).

The language model baseline of the paper. It is trained on the same problems
with the same vocabulary as the world model, by next-token cross-entropy.
``recurrent`` applies one shared block several times (looped transformer), and
``InjectedLoopedEncoder`` is the variant that receives the input embedding
again in every iteration.
"""

from __future__ import annotations

import torch
from torch import nn

from lrjepa.models.layers import (
    LoopedRoPEEncoder,
    LoopedTransformerEncoder,
    RoPETransformerEncoder,
    build_causal_attention_mask,
)


class InjectedLoopedEncoder(nn.Module):
    """Recurrent-depth block after Geiping et al. (2025).

    The state starts at zero and the input embedding ``e`` is added in every
    iteration, ``s <- block(s + e)``. The number of iterations is sampled per
    training batch from a shifted Poisson distribution, and gradients are
    propagated through the last ``bptt_steps`` iterations.
    """

    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4,
                 loop_mean: float = 8.0, loop_min: int = 1, loop_max: int = 32,
                 eval_loops: int = 8, bptt_steps: int = 4):
        super().__init__()
        self.block = RoPETransformerEncoder(d_model, n_heads, ff_mult, 1, 0.0)
        self.loop_mean = float(loop_mean)
        self.loop_min = int(loop_min)
        self.loop_max = int(loop_max)
        self.eval_loops = int(eval_loops)
        self.bptt_steps = int(bptt_steps)

    def sample_num_loops(self) -> int:
        rate = torch.tensor(max(self.loop_mean - 1.0, 0.0))
        loops = 1 + int(torch.poisson(rate).item())
        return min(max(loops, self.loop_min), self.loop_max)

    def forward(self, x, mask=None, num_loops: int | None = None):
        if num_loops is None:
            num_loops = self.sample_num_loops() if self.training else self.eval_loops
        state = torch.zeros_like(x)
        without_grad = max(0, num_loops - self.bptt_steps) if self.training else 0
        with torch.no_grad():
            for _ in range(without_grad):
                state = self.block(state + x, mask=mask)
        for _ in range(num_loops - without_grad):
            state = self.block(state + x, mask=mask)
        return state


LOOPED = (LoopedTransformerEncoder, LoopedRoPEEncoder, InjectedLoopedEncoder)


class DecoderLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 288,
        n_layers: int = 8,
        n_heads: int = 8,
        ff_mult: int = 4,
        max_len: int = 512,
        dropout: float = 0.0,
        recurrent: bool = False,
        train_loop_mean: float = 4.0,
        train_loop_min: int = 1,
        train_loop_max: int = 8,
        eval_loops: int = 4,
        train_loop_distribution: str = "shifted_poisson",
        train_loop_sigma: float = 0.5,
        untie_head: bool = False,
        pos_kind: str = "learned",
    ):
        super().__init__()
        if pos_kind not in {"learned", "rope"}:
            raise ValueError(f"unknown pos_kind: {pos_kind}")
        self.pos_kind = pos_kind
        self.pad_id = pad_id
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        if pos_kind == "learned":
            self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
            nn.init.normal_(self.pos, std=0.02)
        else:
            self.pos = None
        self.n_heads = n_heads
        if recurrent and pos_kind == "rope":
            self.blocks = LoopedRoPEEncoder(
                d_model, n_heads, ff_mult, dropout, train_loop_mean,
                train_loop_min, train_loop_max, eval_loops,
                train_loop_distribution, train_loop_sigma,
            )
        elif pos_kind == "rope":
            self.blocks = RoPETransformerEncoder(
                d_model, n_heads, ff_mult, n_layers, dropout,
            )
        elif recurrent:
            self.blocks = LoopedTransformerEncoder(
                d_model,
                n_heads,
                ff_mult,
                dropout,
                train_loop_mean,
                train_loop_min,
                train_loop_max,
                eval_loops,
                train_loop_distribution,
                train_loop_sigma,
            )
        else:
            layer = nn.TransformerEncoderLayer(
                d_model, n_heads, d_model * ff_mult, dropout,
                activation="gelu", batch_first=True, norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.untied_head = bool(untie_head)
        if self.untied_head:
            # Output matrix kept separate from the input embedding so that a
            # loss applied only at the head cannot reach the encoder through
            # the tied weight.  Initialized as a copy of the embedding, so the
            # model starts exactly where the tied version starts.
            with torch.no_grad():
                self.head.weight.copy_(self.tok.weight)
        else:
            self.head.weight = self.tok.weight  # tied

    def hidden(
        self, tokens: torch.Tensor, num_loops: int | None = None
    ) -> torch.Tensor:
        """Return normalized causal token states for frozen-feature analysis."""
        B, L = tokens.shape
        x = self.tok(tokens)
        if self.pos is not None:
            x = x + self.pos[:, :L]
        valid = tokens != self.pad_id
        mask = build_causal_attention_mask(valid, self.n_heads)
        if isinstance(self.blocks, LOOPED):
            x = self.blocks(x, mask=mask, num_loops=num_loops)
        else:
            if num_loops is not None:
                raise ValueError("num_loops is only valid for recurrent models")
            x = self.blocks(x, mask=mask)
        return self.norm(x)

    def forward(
        self, tokens: torch.Tensor, num_loops: int | None = None
    ) -> torch.Tensor:
        """[B, L] -> [B, L, V] next-token logits."""
        return self.head(self.hidden(tokens, num_loops=num_loops))

    @torch.no_grad()
    def sequence_logprob(
        self, tokens: torch.Tensor, score_from: torch.Tensor
    ) -> torch.Tensor:
        """Sum log p(token_i | tokens_<i) for positions i >= score_from[b],
        ignoring pads. tokens [B, L], score_from [B] -> [B]."""
        logits = self.forward(tokens)  # [B, L, V]
        logp = torch.log_softmax(logits[:, :-1], dim=-1)
        tgt = tokens[:, 1:]
        pick = logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [B, L-1]
        pos = torch.arange(tgt.shape[1], device=tokens.device).unsqueeze(0)
        mask = (pos >= (score_from.unsqueeze(1) - 1)) & (tgt != self.pad_id)
        return (pick * mask).sum(dim=1)
