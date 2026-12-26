"""Shared building blocks: MLPs, token transformers, rotary attention."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def mlp(dims: list[int], out_dim: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(len(dims) - 1):
        layers += [nn.Linear(dims[i], dims[i + 1]), nn.GELU()]
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


def encoder_stack(
    d_model: int, n_layers: int, n_heads: int, ff_mult: float, dropout: float,
) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model,
        n_heads,
        dim_feedforward=int(round(d_model * ff_mult)),
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)


class LoopedTransformerEncoder(nn.Module):
    """A weight-shared Transformer block with a controlled loop schedule.

    During training, one loop count is sampled for the whole batch from a
    clipped shifted-Poisson distribution.  Evaluation is deterministic and
    uses ``eval_loops`` unless the caller explicitly supplies ``num_loops``.
    Sharing one block makes additional evaluation loops test-time
    compute at no additional parameters.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        ff_mult: int,
        dropout: float = 0.0,
        train_loop_mean: float = 4.0,
        train_loop_min: int = 1,
        train_loop_max: int = 8,
        eval_loops: int = 4,
        train_loop_distribution: str = "shifted_poisson",
        train_loop_sigma: float = 0.5,
    ):
        super().__init__()
        if dropout != 0.0:
            raise ValueError("looped reasoning baselines require dropout=0")
        if train_loop_min < 1 or train_loop_max < train_loop_min:
            raise ValueError("invalid loop-count bounds")
        if train_loop_mean < 1:
            raise ValueError("train_loop_mean must be at least one")
        if train_loop_distribution not in {
            "shifted_poisson", "poisson_lognormal"
        }:
            raise ValueError("unknown loop-count distribution")
        if train_loop_sigma < 0:
            raise ValueError("train_loop_sigma must be non-negative")
        if not train_loop_min <= eval_loops <= train_loop_max:
            raise ValueError("eval_loops must lie inside the training bounds")
        self.train_loop_mean = float(train_loop_mean)
        self.train_loop_min = int(train_loop_min)
        self.train_loop_max = int(train_loop_max)
        self.eval_loops = int(eval_loops)
        self.train_loop_distribution = train_loop_distribution
        self.train_loop_sigma = float(train_loop_sigma)
        self.last_num_loops = self.eval_loops
        self.block = nn.TransformerEncoderLayer(
            d_model,
            n_heads,
            dim_feedforward=d_model * ff_mult,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

    def sample_num_loops(self) -> int:
        target_rate = max(self.train_loop_mean - 1.0, 0.0)
        if self.train_loop_distribution == "poisson_lognormal" and target_rate:
            # Geiping et al. (2025), Eq. 1--2: choose the log-normal
            # location so E[rate] equals the requested pre-shift mean.
            sigma = self.train_loop_sigma
            log_rate = (
                torch.log(torch.tensor(target_rate))
                - 0.5 * sigma * sigma
                + sigma * torch.randn(())
            )
            rate = float(torch.exp(log_rate).item())
        else:
            rate = target_rate
        sampled = 1 + int(torch.poisson(torch.tensor(rate)).item())
        return min(max(sampled, self.train_loop_min), self.train_loop_max)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None = None,
        src_key_padding_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
    ) -> torch.Tensor:
        loops = (
            self.sample_num_loops() if self.training else self.eval_loops
        ) if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError("num_loops must be positive")
        self.last_num_loops = loops
        for _ in range(loops):
            x = self.block(
                x,
                src_mask=mask,
                src_key_padding_mask=src_key_padding_mask,
            )
        return x


class TokenTransformer(nn.Module):
    """Tokens [N, L] -> pooled chunk embedding [N, D] (masked mean)."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 256,
        n_layers: int = 2,
        n_heads: int = 4,
        ff_mult: int = 4,
        max_len: int = 48,
        dropout: float = 0.0,
        pos_kind: str = "learned",
    ):
        super().__init__()
        self.pad_id = pad_id
        self.pos_kind = pos_kind
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        if pos_kind == "rope":
            self.pos = None
            self.encoder = RoPETransformerEncoder(
                d_model, n_heads, ff_mult, n_layers, dropout, bidirectional=True,
            )
        else:
            self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
            nn.init.normal_(self.pos, std=0.02)
            self.encoder = encoder_stack(d_model, n_layers, n_heads, ff_mult, dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward_tokens(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return contextual token latents and their validity mask."""
        pad = tokens.eq(self.pad_id)
        key_pad = pad.clone()
        key_pad[pad.all(dim=-1), 0] = False  # keep all-pad rows finite
        x = self.tok(tokens)
        if self.pos is not None:
            x = x + self.pos[:, : tokens.shape[1]]
        h = self.encoder(x, src_key_padding_mask=key_pad)
        return self.norm(h), ~pad

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h, valid = self.forward_tokens(tokens)
        keep = valid.unsqueeze(-1).float()
        pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        return pooled


def build_causal_attention_mask(
    key_valid: torch.Tensor, n_heads: int
) -> torch.Tensor:
    """Bool attention mask [B*H, S, S] (True = blocked): causal + key padding.

    Rows left with no allowed key fall back to attending position 0 so that
    padded positions stay finite (their outputs are never read back).
    """
    B, S = key_valid.shape
    causal = torch.ones(S, S, dtype=torch.bool, device=key_valid.device).tril()
    allowed = causal.unsqueeze(0) & key_valid.unsqueeze(1)
    dead = ~allowed.any(dim=-1)
    allowed[..., 0] |= dead
    return (~allowed).repeat_interleave(n_heads, dim=0)


def causal_attention_mask(length: int, device: torch.device) -> torch.Tensor:
    """Compact shared causal mask (``True`` entries are blocked)."""
    return torch.ones(length, length, dtype=torch.bool, device=device).triu(1)


class RotaryEmbedding(nn.Module):
    """Precomputes cos/sin tables for rotate-half RoPE on a head dimension."""

    def __init__(self, head_dim: int, base: float = 10000.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError("RoPE needs an even head dimension")
        inv_freq = 1.0 / (
            base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, pos_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """pos_ids [..., L] (long) -> cos, sin [..., L, head_dim] (float32)."""
        freqs = pos_ids.to(torch.float32).unsqueeze(-1) * self.inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor,
               sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """q, k [B, H, L, D]; cos, sin [B, L, D] or [L, D] -> rotated q, k."""
    if cos.dim() == 2:
        cos, sin = cos[None, None], sin[None, None]
    else:
        cos, sin = cos[:, None], sin[:, None]
    dtype = q.dtype
    qf, kf = q.float(), k.float()
    q_out = qf * cos + _rotate_half(qf) * sin
    k_out = kf * cos + _rotate_half(kf) * sin
    return q_out.to(dtype), k_out.to(dtype)


def _blocked_mask_to_sdpa(mask: torch.Tensor | None, batch: int,
                          n_heads: int) -> torch.Tensor | None:
    """Bool mask (True = blocked, [B*H, S, S] or [S, S]) ->
    SDPA bool mask (True = attend, [B, H, S, S] or [S, S])."""
    if mask is None:
        return None
    if mask.dtype != torch.bool:
        raise ValueError("RoPE encoder expects a bool attention mask")
    allowed = ~mask
    if allowed.dim() == 2:
        return allowed
    if allowed.dim() == 3:
        S = allowed.shape[-1]
        if allowed.shape[0] == batch * n_heads:
            return allowed.view(batch, n_heads, S, S)
        if allowed.shape[0] == batch:
            return allowed.view(batch, 1, S, S)
    raise ValueError(f"unsupported attention mask shape {tuple(mask.shape)}")


class RoPESelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0,
                 rope_base: float = 10000.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.dropout = dropout
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryEmbedding(self.head_dim, rope_base)

    def forward(self, x: torch.Tensor, pos_ids: torch.Tensor,
                sdpa_mask: torch.Tensor | None) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.n_heads, self.head_dim).unbind(2)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))  # [B, H, L, Dh]
        cos, sin = self.rope(pos_ids)
        q, k = apply_rope(q, k, cos, sin)
        drop = self.dropout if self.training else 0.0
        # CUDA SDPA kernels cap the batch grid at 65535 rows; the JEPA
        # counterfactual predictor batches can exceed that, so chunk.
        chunk = 32768
        if B <= chunk:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=sdpa_mask, dropout_p=drop,
                is_causal=sdpa_mask is None,
            )
        else:
            outs = []
            for i in range(0, B, chunk):
                m = sdpa_mask
                if m is not None and m.dim() == 4 and m.shape[0] == B:
                    m = m[i:i + chunk]
                outs.append(F.scaled_dot_product_attention(
                    q[i:i + chunk], k[i:i + chunk], v[i:i + chunk],
                    attn_mask=m, dropout_p=drop, is_causal=sdpa_mask is None,
                ))
            out = torch.cat(outs, 0)
        return self.out_proj(out.transpose(1, 2).reshape(B, L, D))


class RoPETransformerBlock(nn.Module):
    """Pre-norm transformer block with rotary self-attention."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: float = 4,
                 dropout: float = 0.0, rope_base: float = 10000.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = RoPESelfAttention(d_model, n_heads, dropout, rope_base)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, int(round(d_model * ff_mult)))
        self.linear2 = nn.Linear(int(round(d_model * ff_mult)), d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, pos_ids: torch.Tensor,
                sdpa_mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self.dropout(self.self_attn(self.norm1(x), pos_ids, sdpa_mask))
        x = x + self.dropout(self.linear2(self.dropout(F.gelu(self.linear1(self.norm2(x))))))
        return x


def _default_pos_ids(x: torch.Tensor, pos_ids: torch.Tensor | None) -> torch.Tensor:
    if pos_ids is None:
        return torch.arange(x.shape[1], device=x.device)
    return pos_ids


class RoPETransformerEncoder(nn.Module):
    """Drop-in for ``nn.TransformerEncoder`` (causal/masked use) with RoPE.

    ``forward(x, mask=None, src_key_padding_mask=None, pos_ids=None)``:
    ``mask`` is boolean with True = blocked; with no
    mask the stack is plainly causal.  ``src_key_padding_mask`` (True = pad)
    is folded into the mask.
    """

    def __init__(self, d_model: int, n_heads: int, ff_mult: float = 4,
                 n_layers: int = 1, dropout: float = 0.0,
                 rope_base: float = 10000.0, bidirectional: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.bidirectional = bool(bidirectional)
        self.layers = nn.ModuleList([
            RoPETransformerBlock(d_model, n_heads, ff_mult, dropout, rope_base)
            for _ in range(n_layers)
        ])

    def _sdpa_mask(self, x, mask, src_key_padding_mask):
        B, L, _ = x.shape
        sdpa = _blocked_mask_to_sdpa(mask, B, self.n_heads)
        if sdpa is None and self.bidirectional:
            sdpa = torch.ones(L, L, dtype=torch.bool, device=x.device)
        if src_key_padding_mask is not None:
            keep = ~src_key_padding_mask.bool()  # [B, L] True = valid key
            if sdpa is None:
                causal = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
                sdpa = causal[None, None] & keep[:, None, None, :]
            elif sdpa.dim() == 2:
                sdpa = sdpa[None, None] & keep[:, None, None, :]
            else:
                sdpa = sdpa & keep[:, None, None, :]
            dead = ~sdpa.any(-1, keepdim=True)
            sdpa = sdpa.clone()
            sdpa[..., 0:1] |= dead
        return sdpa

    def forward(self, x, mask=None, src_key_padding_mask=None, pos_ids=None):
        pos_ids = _default_pos_ids(x, pos_ids)
        sdpa = self._sdpa_mask(x, mask, src_key_padding_mask)
        for layer in self.layers:
            x = layer(x, pos_ids, sdpa)
        return x


class LoopedRoPEEncoder(RoPETransformerEncoder):
    """Weight-shared RoPE block with the LoopedTransformerEncoder schedule."""

    def __init__(self, d_model, n_heads, ff_mult, dropout=0.0,
                 train_loop_mean=4.0, train_loop_min=1, train_loop_max=8,
                 eval_loops=4, train_loop_distribution="shifted_poisson",
                 train_loop_sigma=0.5, rope_base=10000.0):
        super().__init__(d_model, n_heads, ff_mult, 1, dropout, rope_base)
        if dropout != 0.0:
            raise ValueError("looped reasoning baselines require dropout=0")
        self.train_loop_mean = float(train_loop_mean)
        self.train_loop_min = int(train_loop_min)
        self.train_loop_max = int(train_loop_max)
        self.eval_loops = int(eval_loops)
        self.train_loop_distribution = train_loop_distribution
        self.train_loop_sigma = float(train_loop_sigma)
        self.last_num_loops = self.eval_loops
        self.block = self.layers[0]

    sample_num_loops = LoopedTransformerEncoder.sample_num_loops

    def forward(self, x, mask=None, src_key_padding_mask=None, num_loops=None,
                pos_ids=None):
        loops = (
            self.sample_num_loops() if self.training else self.eval_loops
        ) if num_loops is None else int(num_loops)
        if loops < 1:
            raise ValueError("num_loops must be positive")
        self.last_num_loops = loops
        pos_ids = _default_pos_ids(x, pos_ids)
        sdpa = self._sdpa_mask(x, mask, src_key_padding_mask)
        for _ in range(loops):
            x = self.block(x, pos_ids, sdpa)
        return x


class RoPEDecoderBlock(nn.Module):
    """Pre-norm decoder block: rotary causal self-attention + cross-attention
    over a memory (no positions on the memory), used by the sentence LM's
    per-sentence token decoder."""

    def __init__(self, d_model: int, n_heads: int, ff_mult: float = 4,
                 dropout: float = 0.0, rope_base: float = 10000.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = RoPESelfAttention(d_model, n_heads, dropout, rope_base)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True,
        )
        self.norm3 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, int(round(d_model * ff_mult)))
        self.linear2 = nn.Linear(int(round(d_model * ff_mult)), d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, memory, pos_ids, sdpa_mask=None):
        x = x + self.dropout(self.self_attn(self.norm1(x), pos_ids, sdpa_mask))
        x = x + self.dropout(self.cross_attn(
            self.norm2(x), memory, memory, need_weights=False)[0])
        x = x + self.dropout(self.linear2(self.dropout(F.gelu(self.linear1(self.norm3(x))))))
        return x


class RoPETransformerDecoder(nn.Module):
    def __init__(self, d_model, n_heads, ff_mult=4, n_layers=2, dropout=0.0,
                 rope_base=10000.0):
        super().__init__()
        self.layers = nn.ModuleList([
            RoPEDecoderBlock(d_model, n_heads, ff_mult, dropout, rope_base)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, tgt, memory, pos_ids=None):
        pos_ids = _default_pos_ids(tgt, pos_ids)
        x = tgt
        for layer in self.layers:
            x = layer(x, memory, pos_ids, None)  # None -> is_causal
        return self.norm(x)
