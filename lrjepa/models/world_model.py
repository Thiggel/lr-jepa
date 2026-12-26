"""LR-JEPA world model.

One causal transformer reads a reasoning trace ``problem, action_1, outcome_1,
action_2, outcome_2, ...``.

* The state ``s_t`` is the hidden state at the last token of ``outcome_t``, and
  ``s_0`` is the hidden state at the end of the problem.
* The action ``a_t`` is the hidden state at the last token of the action text,
  which is encoded in the context of the trace. Candidate actions are encoded in
  the same way as separate blocks that attend to the trace before them.
* The predictor maps ``(s_t, a_t)`` to the state after the action.
* The energy head ``E(s_t, s_{t+h}, s_0)`` scores imagined consequences and is only
  used by the models with a learned energy.

The prediction targets are encoded by the same encoder with gradient
(``target_encoder="online"``) or by its moving average (``target_encoder="ema"``).
Training reads text only. No symbolic state enters any loss.
"""

from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from lrjepa.data.stream import build_block_attention
from lrjepa.models.action_decoder import ObservedActionDecoder
from lrjepa.models.ema import EMATeacher
from lrjepa.models.heads import HorizonEnergyHead, QuasimetricEnergyHead
from lrjepa.models.language_model import DecoderLM
from lrjepa.models.layers import build_causal_attention_mask
from lrjepa.models.outputs import JEPAOutputs
from lrjepa.models.predictor import ActionConditionedPredictor, CausalHistoryPredictor


def _ln(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, x.shape[-1:])


def _check(name: str, value: str, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


class LRJEPA(nn.Module):
    """Encoder, latent predictor and optional heads of LR-JEPA.

    The switches ``energy_*``, ``*_rank``, ``cf_rollout_prediction`` and
    ``latent_rollout_ks`` select which training quantities the forward pass
    computes. The training program derives them from the weights of the losses.
    """

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        ff_mult: int = 4,
        max_len: int = 4096,
        pos_kind: str = "learned",  # learned | rope
        init_from_lm: str | None = None,
        encoder_mode: str = "full",  # full | frozen
        target_encoder: str = "ema",  # online | ema
        teacher_chunk: int = 96,
        predictor_kind: str = "causal",  # causal | mlp
        predictor_layers: int = 2,
        predictor_heads: int = 8,
        predictor_hidden_mult: int = 4,
        predictor_residual: bool = True,
        energy_head_kind: str = "mlp",  # mlp | quasimetric
        energy_hidden_mult: int = 2,
        geo_horizon_input: bool = False,
        energy_cf_feasibility_rank: bool = True,
        energy_cf_scope: str = "all",  # all | invalid_only
        hindsight_long_horizon_rank: bool = False,
        mismatched_goal_rank: bool = False,
        value_detach: bool = False,
        observed_action_ldad: bool = True,
        ldad_max_len: int = 16,
        lm_loss_on: str = "all_solution",  # all_solution | intent
        lm_detach_state: bool = False,
        latent_rollout_ks: tuple[int, ...] = (),
        cf_rollout_prediction: bool = False,
    ):
        super().__init__()
        _check("pos_kind", pos_kind, ("learned", "rope"))
        _check("encoder_mode", encoder_mode, ("full", "frozen"))
        _check("target_encoder", target_encoder, ("online", "ema"))
        _check("predictor_kind", predictor_kind, ("causal", "mlp"))
        _check("energy_head_kind", energy_head_kind, ("mlp", "quasimetric"))
        _check("energy_cf_scope", energy_cf_scope, ("all", "invalid_only"))
        _check("lm_loss_on", lm_loss_on, ("all_solution", "intent"))
        self.pad_id = pad_id
        self.d_model = d_model
        self.encoder_mode = encoder_mode
        self.online_targets = target_encoder == "online"
        self.teacher_chunk = int(teacher_chunk)
        self.predictor_kind = predictor_kind
        self.energy_head_kind = energy_head_kind
        self.energy_cf_feasibility_rank = bool(energy_cf_feasibility_rank)
        self.energy_cf_scope = energy_cf_scope
        self.hindsight_long_horizon_rank = bool(hindsight_long_horizon_rank)
        self.mismatched_goal_rank = bool(mismatched_goal_rank)
        self.value_detach = bool(value_detach)
        self.lm_loss_on = lm_loss_on
        self.lm_detach_state = bool(lm_detach_state)
        self.cf_rollout_prediction = bool(cf_rollout_prediction)
        self.latent_rollout_ks = tuple(sorted({int(k) for k in latent_rollout_ks}))
        if self.latent_rollout_ks and min(self.latent_rollout_ks) < 1:
            raise ValueError("latent_rollout_ks must be >= 1")

        self.encoder = DecoderLM(
            vocab_size=vocab_size, pad_id=pad_id, d_model=d_model,
            n_layers=n_layers, n_heads=n_heads, ff_mult=ff_mult,
            max_len=max_len, untie_head=self.lm_detach_state, pos_kind=pos_kind,
        )
        if init_from_lm:
            ckpt = torch.load(init_from_lm, map_location="cpu", weights_only=False)
            self.encoder.load_state_dict(ckpt["model"], strict=True)
        if encoder_mode == "frozen":
            self.encoder.requires_grad_(False)
        self.teacher = EMATeacher(self.encoder)
        if predictor_kind == "mlp":
            self.predictor = ActionConditionedPredictor(
                d_model, d_model, hidden_mult=predictor_hidden_mult,
                n_hidden_layers=predictor_layers, residual=predictor_residual,
            )
        else:
            self.predictor = CausalHistoryPredictor(
                d_model, d_model, n_layers=predictor_layers,
                n_heads=predictor_heads, residual=predictor_residual,
                pos_kind=pos_kind,
            )
        if energy_head_kind == "quasimetric":
            self.horizon_energy_head = QuasimetricEnergyHead(
                d_model, hidden_mult=energy_hidden_mult,
            )
        else:
            self.horizon_energy_head = HorizonEnergyHead(
                d_model, hidden_mult=energy_hidden_mult,
                use_horizon=geo_horizon_input,
            )
        self.observed_action_decoder = (
            ObservedActionDecoder(d_model, vocab_size, ldad_max_len)
            if observed_action_ldad else None
        )

    # encoding
    def _run_encoder(
        self, enc: DecoderLM, tokens: torch.Tensor,
        allowed: torch.Tensor | None = None,
        pos_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Hidden states [B, L, D] under an arbitrary allowed-attention mask."""
        B, L = tokens.shape
        if allowed is None:
            mask = build_causal_attention_mask(tokens != enc.pad_id, enc.n_heads)
        else:
            mask = (~allowed).repeat_interleave(enc.n_heads, dim=0)
        x = enc.tok(tokens)
        if enc.pos is None:  # rotary embeddings, applied inside the attention
            return enc.norm(enc.blocks(x, mask=mask, pos_ids=pos_ids))
        x = x + (enc.pos[:, :L] if pos_ids is None else enc.pos[0][pos_ids])
        x = enc.blocks(x, mask=mask)
        return enc.norm(x)

    def encode(self, tokens, allowed=None, pos_ids=None, teacher=False):
        if teacher and self.online_targets:
            return checkpoint(
                self._run_encoder, self.encoder, tokens, allowed, pos_ids,
                use_reentrant=False,
            )
        if teacher:
            with torch.no_grad():
                return self._run_encoder(self.teacher.module, tokens, allowed, pos_ids)
        return self._run_encoder(self.encoder, tokens, allowed, pos_ids)

    def teacher_gather(self, tokens, positions):
        if self.online_targets:
            return self._teacher_gather_impl(tokens, positions, self.encoder)
        with torch.no_grad():
            return self._teacher_gather_impl(tokens, positions, self.teacher.module)

    def _teacher_gather_impl(
        self, tokens: torch.Tensor, positions: torch.Tensor, enc_module: nn.Module
    ) -> torch.Tensor:
        """Hidden states [N, P, D] at ``positions`` [N, P] of the padded sequences
        ``tokens`` [N, L], encoded in chunks to bound the memory."""
        outs = []
        for start in range(0, tokens.shape[0], self.teacher_chunk):
            chunk = tokens[start:start + self.teacher_chunk]
            pos = positions[start:start + self.teacher_chunk]
            keep = int((chunk != self.pad_id).any(0).nonzero().max().item()) + 1
            pc = pos.clamp(max=keep - 1)

            def gather(ids, where):
                h = self._run_encoder(enc_module, ids)
                rows = torch.arange(h.shape[0], device=h.device).unsqueeze(1)
                return h[rows, where]

            if self.online_targets and torch.is_grad_enabled():
                outs.append(
                    checkpoint(gather, chunk[:, :keep], pc, use_reentrant=False)
                )
            else:
                outs.append(gather(chunk[:, :keep], pc))
        return torch.cat(outs, 0)

    def update_teachers(self, momentum: float) -> None:
        self.teacher.update(self.encoder, 0.0 if self.online_targets else momentum)

    # latent dynamics and energy
    def predict(self, states: torch.Tensor, actions: torch.Tensor,
                state_history=None, action_history=None) -> torch.Tensor:
        """One-step prediction. MLP: Markov in (state, action).  Causal: the
        observed prefix history is supplied and the action appended."""
        if self.predictor_kind == "mlp":
            return self.predictor(states, actions)
        return self.predictor.rollout(
            states, actions.unsqueeze(1), state_history, action_history
        )[:, 0]

    def imagine(self, root: torch.Tensor, action_codes: torch.Tensor,
                action_mask: torch.Tensor, state_history=None,
                action_history=None, return_prefixes: bool = False):
        """Recursive rollout; masked actions are absorbing no-ops.
        root [N, D], action_codes [N, H, D], action_mask [N, H] -> endpoint
        [N, D] (and, optionally, every prefix state [N, H+1, D] where
        prefix 0 is the root)."""
        H = action_codes.shape[1]
        prefixes = [root]
        if self.predictor_kind == "mlp":
            endpoint = root
            for h in range(H):
                proposed = self.predictor(endpoint, action_codes[:, h])
                endpoint = torch.where(
                    action_mask[:, h].unsqueeze(-1), proposed, endpoint
                )
                prefixes.append(endpoint)
        else:
            raw = self.predictor.rollout(
                root, action_codes, state_history, action_history
            )
            endpoint = root
            for h in range(H):
                endpoint = torch.where(
                    action_mask[:, h].unsqueeze(-1), raw[:, h], endpoint
                )
                prefixes.append(endpoint)
        if return_prefixes:
            return endpoint, torch.stack(prefixes, 1)
        return endpoint

    def energy(self, root, endpoint, initial, horizon=1):
        return self.horizon_energy_head(root, endpoint, initial, horizon)

    # training pass
    def forward(self, batch: dict) -> JEPAOutputs:
        tokens = batch["tokens"]
        B, L = tokens.shape
        device = tokens.device
        bidx = torch.arange(B, device=device)
        allowed = build_block_attention(
            tokens, self.pad_id, batch["main_len"], batch["anchor_pos"],
            batch["phrase_id"],
        )
        H = self.encode(tokens, allowed, batch["pos_ids"])
        Ht = self.encode(tokens, allowed, batch["pos_ids"], teacher=True)
        s_pos, a_pos = batch["s_pos"], batch["a_pos"]
        step_mask = batch["step_mask"]
        s_all = H[bidx.unsqueeze(1), s_pos]  # [B, T+1, D]
        s_all_t = Ht[bidx.unsqueeze(1), s_pos]
        s0, step_states, prev_states = s_all[:, 0], s_all[:, 1:], s_all[:, :-1]
        s0_t, step_states_t = s_all_t[:, 0], s_all_t[:, 1:]
        actions = H[bidx.unsqueeze(1), a_pos]  # [B, T, D]
        cat_vecs = H[bidx.unsqueeze(1), batch["cat_last"]]  # [B, Ncat, D]
        if self.predictor_kind == "mlp":
            preds = self.predictor(prev_states, actions)
        else:
            preds = self.predictor(prev_states, actions, valid=step_mask)
        extras: dict = {}
        # language model head on the trace itself, without the candidate phrases
        Lm = int(batch["main_len"].max().item())
        h_lm = H[:, :Lm]
        if self.lm_detach_state:
            # The language model head is untied in this mode, so its loss does
            # not reach any encoder parameter.
            h_lm = h_lm.detach()
        extras["lm_logits"] = self.encoder.head(h_lm)
        extras["lm_mask"] = batch["lm_mask"][:, :Lm]
        extras["lm_tokens"] = tokens[:, :Lm]
        if self.observed_action_decoder is not None:
            extras["observed_action_logits"] = self.observed_action_decoder(
                step_states - prev_states
            )
        if self.latent_rollout_ks:
            self._latent_rollout(
                extras, prev_states, actions, step_states_t, step_mask
            )
        if self.mismatched_goal_rank and B > 1:
            # The same transitions scored with the own problem as goal input and
            # with the problem of the next item in the batch.
            s0_mis = torch.roll(s0, 1, dims=0)
            g_prev, g_step = prev_states, step_states
            g_own, g_mis = s0, s0_mis
            if self.value_detach:
                g_prev, g_step = prev_states.detach(), step_states.detach()
                g_own, g_mis = s0.detach(), s0_mis.detach()
            extras["energy_goal_own"] = self.energy(g_prev, g_step, g_own, 1)
            extras["energy_goal_mis"] = self.energy(g_prev, g_step, g_mis, 1)
        extras["s0_tgt"] = s0_t
        extras["prev_states_tgt"] = torch.cat(
            [s0_t.unsqueeze(1), step_states_t[:, :-1]], dim=1
        )
        out = JEPAOutputs(
            s0=s0, step_states=step_states, prev_states=prev_states,
            step_states_tgt=step_states_t, actions=actions,
            preds=preds, step_mask=step_mask, extras=extras,
        )
        if "ga_cand_cat" in batch and (batch["ga_t"] >= 0).any():
            self._geo_rank(batch, out, cat_vecs, s_all, s_all_t)
        return out

    def _latent_rollout(self, extras, prev_states, actions, step_states_t,
                        step_mask) -> None:
        """k-step latent rollout along the TRUE observed action sequence.

        From every anchor state s_t the predictor is rolled forward k steps
        using the observed actions a_t..a_{t+k-1} (reusing ``imagine``, the
        same recursive machinery planning uses) and the k-step imagined state
        is regressed onto the encoded s_{t+k}.  A single rollout of
        length max(ks) yields every prefix, so all k are free.
        """
        B, T, D = prev_states.shape
        ks = self.latent_rollout_ks
        kmax = max(ks)
        pad_a = F.pad(actions, (0, 0, 0, kmax - 1))
        pad_m = F.pad(step_mask.float(), (0, kmax - 1))
        pad_t = F.pad(step_states_t, (0, 0, 0, kmax - 1))
        codes = torch.stack([pad_a[:, j:j + T] for j in range(kmax)], 2)
        steps = torch.stack([pad_m[:, j:j + T] for j in range(kmax)], 2)
        valid = steps.cumprod(-1)  # [B, T, kmax]: all of a_t..a_{t+k-1} exist
        hist_s = hist_a = None
        if self.predictor_kind == "causal":
            # For anchor t the predictor reads the observed prefix s_0..s_t and
            # a_0..a_{t-1}. Later positions hold the anchor state and a zero
            # action, as in ``_histories``.
            t_idx = torch.arange(T, device=prev_states.device)
            keep_s = t_idx.view(1, T, 1) >= t_idx.view(1, 1, T)   # j <= t
            hist_s = torch.where(
                keep_s.unsqueeze(-1),
                prev_states.unsqueeze(1).expand(B, T, T, D),
                prev_states.unsqueeze(2).expand(B, T, T, D),
            ).reshape(B * T, T, D)
            keep_a = t_idx.view(1, T, 1) > t_idx.view(1, 1, T)    # j < t
            hist_a = torch.where(
                keep_a.unsqueeze(-1),
                actions.unsqueeze(1).expand(B, T, T, D),
                torch.zeros(1, 1, 1, D, dtype=actions.dtype,
                            device=actions.device),
            ).reshape(B * T, T, D)
            # The last slot is never a past action of any anchor.
            hist_a = hist_a[:, : T - 1]
            hist_s = hist_s[:, : T]
        _, prefixes = self.imagine(
            prev_states.reshape(B * T, D),
            codes.reshape(B * T, kmax, D),
            steps.reshape(B * T, kmax) > 0,
            hist_s, hist_a,
            return_prefixes=True,
        )
        prefixes = prefixes.reshape(B, T, kmax + 1, D)
        preds, tgts, masks = [], [], []
        for k in ks:
            preds.append(prefixes[:, :, k])
            tgts.append(pad_t[:, k - 1:k - 1 + T])
            masks.append(valid[:, :, k - 1])
        extras["rollout_preds"] = torch.stack(preds, 2)     # [B, T, K, D]
        extras["rollout_targets"] = torch.stack(tgts, 2).detach()
        extras["rollout_valid"] = torch.stack(masks, 2)     # [B, T, K]
        extras["rollout_ks"] = ks
        with torch.no_grad():
            for i, k in enumerate(ks):
                cos = F.cosine_similarity(
                    _ln(preds[i].float()), _ln(tgts[i].float()), dim=-1
                )
                m = masks[i]
                extras[f"diag_rollout_cos_k{k}"] = (
                    (cos * m).sum() / m.sum().clamp(min=1.0)
                )

    def _geo_rank(self, batch, out, cat_vecs, s_all, s_all_t) -> None:
        tokens = batch["tokens"]
        B = tokens.shape[0]
        device = tokens.device
        bidx = torch.arange(B, device=device)
        valid_b = batch["ga_t"] >= 0
        t = batch["ga_t"].clamp(min=0)
        s_anchor = s_all[bidx, t]  # online state before the anchor step
        s0 = out.s0
        cand_cat = batch["ga_cand_cat"]  # [B, C]
        cand_valid = batch["ga_cand_valid"] & valid_b.unsqueeze(1)
        C = cand_cat.shape[1]
        K = C - 1
        a_cand = cat_vecs[bidx.unsqueeze(1), cand_cat]  # [B, C, D]
        hist_s = hist_a = None
        if self.predictor_kind == "causal":
            hist_s, hist_a = self._histories(out, t)
            flat_hist_s = hist_s.repeat_interleave(C, 0)
            flat_hist_a = hist_a.repeat_interleave(C, 0)
            preds_cand = self.predict(
                s_anchor.repeat_interleave(C, 0), a_cand.reshape(B * C, -1),
                flat_hist_s, flat_hist_a,
            ).reshape(B, C, -1)
        else:
            preds_cand = self.predictor(
                s_anchor.unsqueeze(1).expand(-1, C, -1), a_cand
            )
        preds_alt = preds_cand[:, 1:]
        root_c = s_anchor.unsqueeze(1).expand(-1, C, -1)
        if self.value_detach:
            energies = self.energy(
                root_c.detach(), preds_cand.detach(), s0.detach(), 1
            )
        else:
            energies = self.energy(root_c, preds_cand, s0, 1)  # [B, C]
        if self.energy_cf_feasibility_rank and K > 0:
            cf_valid = cand_valid[:, 1:]
            if self.energy_cf_scope == "invalid_only":
                cf_valid = cf_valid & batch["ga_alt_invalid"]
            out.extras["energy_cf_exec"] = energies[:, 0]
            out.extras["energy_cf_alt"] = energies[:, 1:]
            out.extras["energy_cf_valid"] = cf_valid
        # target encodings of the rendered rollout texts
        with (contextlib.nullcontext() if self.online_targets else torch.no_grad()):
            last = out.step_mask.sum(1).clamp(min=1)
            goal = s_all_t[bidx, last]  # encoded solved state
            rt = batch["ga_roll_tokens"]  # [B, C, R, Lr]
            _, _, R, Lr = rt.shape
            rv = batch["ga_roll_valid"] & valid_b.view(B, 1, 1)
            flat = rt.reshape(B * C * R, Lr)
            active = rv.reshape(-1)
            positions = torch.stack(
                [batch["ga_roll_first"].reshape(-1),
                 batch["ga_roll_leaf"].reshape(-1)], dim=1
            )
            gathered = torch.zeros(
                B * C * R, 2, self.d_model, device=device, dtype=s0.dtype
            )
            if active.any():
                gathered[active] = self.teacher_gather(
                    flat[active], positions[active]
                ).to(gathered.dtype)
            first = gathered[:, 0].reshape(B, C, R, -1)
            leaf = gathered[:, 1].reshape(B, C, R, -1)
            d_rollout = (_ln(leaf) - _ln(goal).view(B, 1, 1, -1)).abs().mean(-1)
            d_rollout = d_rollout.masked_fill(~rv, float("inf"))
            d = d_rollout.amin(-1)  # best-of-R per candidate
            label_valid = rv.any(-1) & cand_valid
            # true next states of the alternatives (first rollout of each)
            s_alt_true = first[:, 1:, 0]  # [B, K, D]
            if self.online_targets:
                d, label_valid = d.detach(), label_valid.detach()
        # one-step ranking + pair-difference regression
        out.extras["ga_energy"] = energies
        out.extras["ga_label"] = d
        out.extras["ga_valid"] = label_valid
        out.extras["ga_cf_pred"] = preds_alt
        out.extras["ga_cf_target"] = s_alt_true
        out.extras["ga_cf_valid"] = cand_valid[:, 1:] & rv[:, 1:, 0]
        # horizon endpoint ranking over imagined rollouts
        act = batch["ga_roll_act"]  # [B, C, R, H]
        act_mask = batch["ga_roll_act_mask"] & rv.unsqueeze(-1)
        Hh = act.shape[-1]
        codes = cat_vecs[
            bidx.view(B, 1, 1, 1), act
        ].reshape(B * C * R, Hh, -1)
        root = s_anchor.unsqueeze(1).unsqueeze(1).expand(-1, C, R, -1).reshape(
            B * C * R, -1
        )
        flat_mask = act_mask.reshape(B * C * R, Hh)
        if self.predictor_kind == "causal":
            endpoint, prefixes = self.imagine(
                root, codes, flat_mask,
                hist_s.repeat_interleave(C * R, 0),
                hist_a.repeat_interleave(C * R, 0), return_prefixes=True,
            )
        else:
            endpoint, prefixes = self.imagine(
                root, codes, flat_mask, return_prefixes=True
            )
        initial = s0.unsqueeze(1).unsqueeze(1).expand(-1, C, R, -1).reshape(
            B * C * R, -1
        )
        horizon = batch["ga_requested_horizon"].view(B, 1, 1).expand(
            B, C, R
        ).reshape(-1)
        e_root, e_end, e_init = root, endpoint, initial
        if self.value_detach:
            e_root, e_end, e_init = root.detach(), endpoint.detach(), initial.detach()
        out.extras["ga_horizon_energy"] = self.energy(
            e_root, e_end, e_init, horizon
        ).reshape(B, C, R)
        out.extras["ga_horizon_label"] = d_rollout
        out.extras["ga_horizon_valid"] = rv & act_mask.any(-1)
        # Latent prediction along counterfactual rollouts. prefixes[:, h] is the
        # imagined state after h actions, ga_roll_spos[..., h-1] is the position of
        # the matching outcome in the rollout text.
        if self.cf_rollout_prediction and "ga_roll_spos" in batch:
            with torch.no_grad():
                spos_flat = batch["ga_roll_spos"].reshape(B * C * R, Hh)
                t_states = torch.zeros(
                    B * C * R, Hh, self.d_model, device=device, dtype=s0.dtype
                )
                if active.any():
                    t_states[active] = self.teacher_gather(
                        flat[active], spos_flat[active]
                    ).to(t_states.dtype)
            out.extras["cf_roll_pred"] = prefixes[:, 1:Hh + 1]
            out.extras["cf_roll_tgt"] = t_states
            out.extras["cf_roll_valid"] = flat_mask & active.view(-1, 1)
        # Feasibility contrast along imagined prefixes. At depth h >= 1 the rollout
        # action h (feasible) is compared with actions that are infeasible in that
        # rollout state. Both are imagined from the same prefix and scored with the
        # anchor state as root, as in the deeper steps of planning.
        if (
            self.energy_cf_feasibility_rank
            and "ga_roll_cf" in batch
            and batch["ga_roll_cf_mask"].any()
        ):
            cf = batch["ga_roll_cf"]  # [B, C, R, H, Kc]
            cf_mask = batch["ga_roll_cf_mask"] & act_mask.unsqueeze(-1)
            Kc = cf.shape[-1]
            depth_ok = torch.zeros(Hh, dtype=torch.bool, device=device)
            depth_ok[1:] = True  # depth 0 is the anchor contrast above
            cf_mask = cf_mask & depth_ok.view(1, 1, 1, Hh, 1)
            if cf_mask.any():
                N = B * C * R
                cf_codes = cat_vecs[
                    bidx.view(B, 1, 1, 1, 1), cf
                ].reshape(N, Hh, Kc, -1)
                pre = prefixes[:, :Hh]  # [N, H, D] state before action h
                # one-step prediction from every imagined prefix, without history
                if self.predictor_kind == "causal":
                    Dm = pre.shape[-1]
                    exec_next = self.predictor(
                        pre.reshape(-1, Dm), codes[:, :Hh].reshape(-1, Dm)
                    ).reshape(N, Hh, Dm)
                    cf_next = self.predictor(
                        pre.unsqueeze(2).expand(-1, -1, Kc, -1)
                        .reshape(-1, Dm),
                        cf_codes.reshape(-1, Dm),
                    ).reshape(N, Hh, Kc, Dm)
                else:
                    exec_next = self.predictor(pre, codes)  # [N, H, D]
                    cf_next = self.predictor(
                        pre.unsqueeze(2).expand(-1, -1, Kc, -1), cf_codes
                    )  # [N, H, Kc, D]
                root_h = root.unsqueeze(1).expand(-1, Hh, -1)
                init_h = initial.unsqueeze(1).expand(-1, Hh, -1)
                e_exec_d = self.energy(root_h, exec_next, init_h, 1)  # [N, H]
                e_cf_d = self.energy(
                    root_h.unsqueeze(2).expand(-1, -1, Kc, -1), cf_next,
                    init_h.unsqueeze(2).expand(-1, -1, Kc, -1), 1,
                )  # [N, H, Kc]
                valid_d = cf_mask.reshape(N, Hh, Kc)
                keep = valid_d.any(-1).reshape(-1)  # [N*H]
                exec_flat = e_exec_d.reshape(-1)[keep]
                cf_flat = e_cf_d.reshape(-1, Kc)[keep]
                valid_flat = valid_d.reshape(-1, Kc)[keep]
                prev_exec = out.extras.get("energy_cf_exec")
                if prev_exec is not None:
                    prev_alt = out.extras["energy_cf_alt"]
                    prev_valid = out.extras["energy_cf_valid"]
                    Kmax = max(prev_alt.shape[1], Kc)
                    prev_alt = F.pad(prev_alt, (0, Kmax - prev_alt.shape[1]))
                    prev_valid = F.pad(prev_valid, (0, Kmax - prev_valid.shape[1]))
                    cf_flat = F.pad(cf_flat, (0, Kmax - Kc))
                    valid_flat = F.pad(valid_flat, (0, Kmax - Kc))
                    out.extras["energy_cf_exec"] = torch.cat([prev_exec, exec_flat])
                    out.extras["energy_cf_alt"] = torch.cat([prev_alt, cf_flat])
                    out.extras["energy_cf_valid"] = torch.cat([prev_valid, valid_flat])
                else:
                    out.extras["energy_cf_exec"] = exec_flat
                    out.extras["energy_cf_alt"] = cf_flat
                    out.extras["energy_cf_valid"] = valid_flat
                out.extras["energy_cf_depth_pairs"] = valid_flat.sum()
                with torch.no_grad():
                    # diagnostic: fraction of depth pairs already ordered
                    ordered = (exec_flat.unsqueeze(1) < cf_flat) & valid_flat
                    out.extras["energy_cf_depth_acc"] = (
                        ordered.sum().float() / valid_flat.sum().clamp(min=1)
                    )

        # hindsight long-horizon endpoint ranking
        if self.hindsight_long_horizon_rank and "ga_hl_act" in batch:
            self._hindsight_long_rank(
                out, batch, cat_vecs, s_anchor, goal, t, valid_b,
                hist_s, hist_a,
            )

    def _hindsight_long_rank(self, out, batch, cat_vecs, s_anchor, goal, t,
                             valid_b, hist_s=None, hist_a=None) -> None:
        """Long-horizon endpoint ranking toward the achieved terminal state.

        From the anchor state s_t the predictor imagines the observed
        continuation a_t..a_{t+h-1} and random feasible rollouts of the same
        length (``ga_hl_act``), with h drawn up to the remaining trajectory
        length. The goal input of the energy is the terminal state that the
        trajectory reached. ``HindsightLongHorizonRank`` asks for lower energy at
        the endpoint of the observed continuation.
        """
        actions, step_mask = out.actions, out.step_mask
        B, T, D = actions.shape
        device = actions.device
        bidx = torch.arange(B, device=device)
        h = batch["ga_hl_h"].clamp(min=1)                      # [B]
        hl_valid = (batch["ga_hl_h"] > 0) & valid_b            # [B]
        Hl = max(int(h.max().item()), 1)
        ar = torch.arange(Hl, device=device).view(1, Hl)
        idx = (t.unsqueeze(1) + ar).clamp(max=T - 1)
        obs_codes = actions[bidx.unsqueeze(1), idx]            # [B, Hl, D]
        obs_mask = (
            (ar < h.unsqueeze(1)) & step_mask.gather(1, idx)
            & hl_valid.unsqueeze(1)
        )
        pos_end = self.imagine(s_anchor, obs_codes, obs_mask, hist_s, hist_a)
        neg = batch["ga_hl_act"]                               # [B, Rl, Hn]
        neg_mask = batch["ga_hl_act_mask"] & hl_valid.view(B, 1, 1)
        Rl, Hn = neg.shape[1], neg.shape[2]
        neg_codes = cat_vecs[bidx.view(B, 1, 1), neg]          # [B, Rl, Hn, D]
        neg_end = self.imagine(
            s_anchor.repeat_interleave(Rl, 0),
            neg_codes.reshape(B * Rl, Hn, D),
            neg_mask.reshape(B * Rl, Hn),
            hist_s.repeat_interleave(Rl, 0) if hist_s is not None else None,
            hist_a.repeat_interleave(Rl, 0) if hist_a is not None else None,
        ).reshape(B, Rl, D)
        hz = h.to(s_anchor.dtype)
        e_root, e_pos, e_neg = s_anchor, pos_end, neg_end
        if self.value_detach:
            e_root, e_pos, e_neg = (
                s_anchor.detach(), pos_end.detach(), neg_end.detach()
            )
        out.extras["energy_hl_obs"] = self.energy(e_root, e_pos, goal, hz)
        out.extras["energy_hl_neg"] = self.energy(
            e_root.unsqueeze(1).expand(-1, Rl, -1), e_neg, goal,
            hz.unsqueeze(1),
        )
        out.extras["energy_hl_valid"] = (
            neg_mask.any(-1) & obs_mask.any(-1).unsqueeze(1)
        )

    # planning interface
    def _histories(self, out, t):
        """Teacher-forced prefix (s_0..s_t, a_0..a_{t-1}) padded per row for
        the causal predictor; positions after t are masked by truncation to
        the max anchor (the predictor is causal, so extra suffix is harmless
        only if we cut at t: we therefore zero actions beyond t)."""
        states_all = torch.cat([out.s0.unsqueeze(1), out.step_states], 1)
        tmax = int(t.max().item())
        hist_s = states_all[:, : tmax + 1]
        hist_a = out.actions[:, :tmax]
        # rows with smaller t: the extra history would leak the future.  We
        # therefore mask by replacing with the anchor state/zero action;
        # a causal predictor reading them sees a stalled no-op prefix.
        B = t.shape[0]
        ar = torch.arange(tmax + 1, device=t.device).view(1, -1)
        keep_s = ar <= t.view(B, 1)
        anchor = states_all[torch.arange(B, device=t.device), t]
        hist_s = torch.where(keep_s.unsqueeze(-1), hist_s, anchor.unsqueeze(1))
        keep_a = ar[:, :tmax] < t.view(B, 1)
        hist_a = torch.where(keep_a.unsqueeze(-1), hist_a, torch.zeros_like(hist_a))
        return hist_s, hist_a

    @torch.no_grad()
    def encode_candidates_in_context(
        self, history: list[int], phrases: list[list[int]], device
    ) -> torch.Tensor:
        """Intent phrases encoded after ``history`` with the phrase block:
        returns [n, D] action vectors (hidden at each phrase's last token)."""
        P = len(history)
        total = P + sum(len(p) for p in phrases)
        tokens = torch.full((1, total), self.pad_id, dtype=torch.long)
        pos = torch.zeros((1, total), dtype=torch.long)
        pid = torch.full((1, total), -1, dtype=torch.long)
        tokens[0, :P] = torch.tensor(history)
        pos[0, :P] = torch.arange(P)
        last = []
        cur = P
        for j, p in enumerate(phrases):
            k = len(p)
            tokens[0, cur:cur + k] = torch.tensor(p)
            pos[0, cur:cur + k] = P + torch.arange(k)
            pid[0, cur:cur + k] = j
            last.append(cur + k - 1)
            cur += k
        tokens, pos, pid = tokens.to(device), pos.to(device), pid.to(device)
        allowed = build_block_attention(
            tokens, self.pad_id, torch.tensor([P], device=device),
            torch.tensor([P - 1], device=device), pid,
        )
        h = self.encode(tokens, allowed, pos)
        return h[0, torch.tensor(last, device=device)]
