"""Token streams for the state encoder.

One causal transformer reads a whole trajectory as one token sequence,
``prompt, action_1, outcome_1, ..., action_T, outcome_T``, exactly as a token
language model would.  This module turns the items of a
:class:`~lrjepa.data.trajectories.TrajectoryDataset` into tensors:

* the main stream with its boundary positions.  ``s_pos`` marks the state after
  every outcome, ``a_pos`` the last token of every action;
* the action catalogue of the problem, appended as blocks of tokens.  Each
  block sees the main stream up to the anchor state and its own earlier tokens,
  so all candidate actions are encoded in context with one forward pass;
* one stream per counterfactual action and random continuation, which the
  target encoder reads.

Every exported tensor holds token ids or positions of tokens.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset, Sampler


def _cat(lists: list[list[int]]) -> list[int]:
    return [tok for chunk in lists for tok in chunk]


class StreamDataset(Dataset):
    """Token streams of a dataset built with ``all_action_supervision=True``.

    ``lm_loss_on`` selects the tokens that ``lm_mask`` marks for a language
    modelling loss: actions only (``intent``) or actions and outcomes
    (``all_solution``).
    """

    def __init__(self, base, lm_loss_on: str = "all_solution"):
        if lm_loss_on not in {"intent", "all_solution"}:
            raise ValueError(f"unknown lm_loss_on: {lm_loss_on}")
        if not base.all_action_supervision:
            raise ValueError(
                "StreamDataset needs the action catalogue "
                "(all_action_supervision=True)"
            )
        self.base = base
        self.lm_loss_on = lm_loss_on
        self.vocab = base.vocab
        self._invalid_tokens = tuple(base.vocab.encode(base.INVALID_OUTCOME))

    def __len__(self) -> int:
        return len(self.base)

    def problem(self, index: int):
        return self.base.problem(index)

    def __getitem__(self, index: int) -> dict:
        item = self.base[index]
        prompt = _cat(item["prompt"])
        tokens = list(prompt)
        lm_mask = [False] * len(prompt)
        s_pos = [len(prompt) - 1]
        a_pos = []
        for action, outcome in zip(item["actions"], item["steps"]):
            tokens.extend(action)
            lm_mask.extend([True] * len(action))
            a_pos.append(len(tokens) - 1)
            tokens.extend(outcome)
            lm_mask.extend([self.lm_loss_on == "all_solution"] * len(outcome))
            s_pos.append(len(tokens) - 1)
        catalogue = [list(p) for p in item["action_candidate_tokens"]]
        cat_index = {tuple(p): i for i, p in enumerate(catalogue)}
        out = {
            "tokens": tokens,
            "lm_mask": lm_mask,
            "s_pos": s_pos,
            "a_pos": a_pos,
            "action_tokens": [list(a) for a in item["actions"]],
            "action_cat": [cat_index[tuple(a)] for a in item["actions"]],
            "catalogue": catalogue,
            "index": index,
            "n_necessary": item["n_necessary"],
        }
        if "ga_t" in item:
            t = int(item["ga_t"])
            anchor_pos = s_pos[t]
            prefix = tokens[: anchor_pos + 1]
            cand_cat = [cat_index[tuple(item["actions"][t])]]
            cand_cat += [cat_index[tuple(a)] for a in item["ga_alt_actions"]]
            alt_invalid = [
                tuple(st) == self._invalid_tokens for st in item["ga_alt_steps"]
            ]
            roll_tokens, roll_first, roll_leaf, roll_act = [], [], [], []
            roll_cf = []
            roll_cf_kind = []
            roll_spos = []  # end position of every rollout outcome
            cf_rollouts = item.get("ga_rollout_cf_actions")
            cf_kinds = item.get("ga_rollout_cf_kinds")
            for c, (step_rollouts, action_rollouts) in enumerate(zip(
                item["ga_rollout_steps"], item["ga_rollout_actions"]
            )):
                c_tokens, c_first, c_leaf, c_act, c_cf = [], [], [], [], []
                c_cf_kind = []
                c_spos = []
                for r, (outcomes, actions) in enumerate(
                    zip(step_rollouts, action_rollouts)
                ):
                    if cf_rollouts is not None:
                        # infeasible actions at the state before rollout
                        # step h, as catalogue indices
                        c_cf.append([
                            [cat_index[tuple(a)] for a in depth_cf]
                            for depth_cf in cf_rollouts[c][r]
                        ])
                        if cf_kinds is not None:
                            c_cf_kind.append(
                                [list(d) for d in cf_kinds[c][r]]
                            )
                    seq = list(prefix)
                    first = None
                    # the first t outcomes belong to the observed prefix
                    new_outcomes = outcomes[t:]
                    acts = []
                    spos = []
                    for h, (a, o) in enumerate(zip(actions, new_outcomes)):
                        seq.extend(a)
                        seq.extend(o)
                        if h == 0:
                            first = len(seq) - 1
                        acts.append(cat_index[tuple(a)])
                        spos.append(len(seq) - 1)
                    c_tokens.append(seq)
                    c_first.append(first if first is not None else len(seq) - 1)
                    c_leaf.append(len(seq) - 1)
                    c_act.append(acts)
                    c_spos.append(spos)
                roll_tokens.append(c_tokens)
                roll_first.append(c_first)
                roll_leaf.append(c_leaf)
                roll_act.append(c_act)
                roll_cf.append(c_cf)
                roll_cf_kind.append(c_cf_kind)
                roll_spos.append(c_spos)
            out.update(
                ga_t=t,
                ga_anchor_pos=anchor_pos,
                ga_horizon=int(item["ga_horizon"]),
                ga_cand_cat=cand_cat,
                ga_alt_invalid=alt_invalid,
                ga_roll_tokens=roll_tokens,
                ga_roll_first=roll_first,
                ga_roll_leaf=roll_leaf,
                ga_roll_act=roll_act,
                ga_roll_cf=roll_cf,
                ga_roll_cf_kind=roll_cf_kind,
                ga_roll_spos=roll_spos,
            )
            if "ga_hl_actions" in item:
                out["ga_hl_h"] = int(item["ga_hl_h"])
                out["ga_hl_act"] = [
                    [cat_index[tuple(a)] for a in seq]
                    for seq in item["ga_hl_actions"]
                ]
        return out


def collate_stream(batch: list[dict], pad_id: int) -> dict:
    """Pad a list of :class:`StreamDataset` items into tensors."""
    B = len(batch)
    main_len = [len(b["tokens"]) for b in batch]
    cat_n = [len(b["catalogue"]) for b in batch]
    cat_len = [sum(len(p) for p in b["catalogue"]) for b in batch]
    L = max(m + c for m, c in zip(main_len, cat_len))
    tokens = torch.full((B, L), pad_id, dtype=torch.long)
    pos_ids = torch.zeros((B, L), dtype=torch.long)
    phrase_id = torch.full((B, L), -1, dtype=torch.long)
    lm_mask = torch.zeros((B, L), dtype=torch.bool)
    T = max(len(b["a_pos"]) for b in batch)
    La = max(len(a) for b in batch for a in b["action_tokens"])
    s_pos = torch.zeros((B, T + 1), dtype=torch.long)
    a_pos = torch.zeros((B, T), dtype=torch.long)
    step_mask = torch.zeros((B, T), dtype=torch.bool)
    action_tokens = torch.full((B, T, La), pad_id, dtype=torch.long)
    action_cat = torch.zeros((B, T), dtype=torch.long)
    Ncat = max(cat_n)
    cat_last = torch.zeros((B, Ncat), dtype=torch.long)
    cat_mask = torch.zeros((B, Ncat), dtype=torch.bool)
    anchor_pos = torch.zeros(B, dtype=torch.long)
    ga_t = torch.full((B,), -1, dtype=torch.long)
    for i, b in enumerate(batch):
        m = main_len[i]
        tokens[i, :m] = torch.tensor(b["tokens"])
        pos_ids[i, :m] = torch.arange(m)
        lm_mask[i, :m] = torch.tensor(b["lm_mask"])
        n = len(b["a_pos"])
        s_pos[i, : n + 1] = torch.tensor(b["s_pos"])
        a_pos[i, :n] = torch.tensor(b["a_pos"])
        step_mask[i, :n] = True
        for t, a in enumerate(b["action_tokens"]):
            action_tokens[i, t, : len(a)] = torch.tensor(a)
        action_cat[i, :n] = torch.tensor(b["action_cat"])
        # Catalogue block.  Without a ranking anchor the block still exists
        # (attends to the full stream end) but is unused by the losses.
        anchor = int(b.get("ga_anchor_pos", b["s_pos"][-1]))
        anchor_pos[i] = anchor
        cursor = m
        for j, phrase in enumerate(b["catalogue"]):
            k = len(phrase)
            tokens[i, cursor:cursor + k] = torch.tensor(phrase)
            pos_ids[i, cursor:cursor + k] = anchor + 1 + torch.arange(k)
            phrase_id[i, cursor:cursor + k] = j
            cat_last[i, j] = cursor + k - 1
            cat_mask[i, j] = True
            cursor += k
        if "ga_t" in b:
            ga_t[i] = b["ga_t"]
    out = {
        "tokens": tokens,
        "pos_ids": pos_ids,
        "phrase_id": phrase_id,
        "main_len": torch.tensor(main_len),
        "anchor_pos": anchor_pos,
        "lm_mask": lm_mask,
        "s_pos": s_pos,
        "a_pos": a_pos,
        "step_mask": step_mask,
        "action_tokens": action_tokens,
        "action_cat": action_cat,
        "cat_last": cat_last,
        "cat_mask": cat_mask,
        "index": torch.tensor([b["index"] for b in batch]),
        "n_necessary": torch.tensor([b["n_necessary"] for b in batch]),
        "ga_t": ga_t,
    }
    ga_items = [b for b in batch if "ga_t" in b]
    if ga_items:
        C = max(len(b["ga_cand_cat"]) for b in ga_items)
        R = max(len(c) for b in ga_items for c in b["ga_roll_tokens"])
        H = max(
            (len(a) for b in ga_items for c in b["ga_roll_act"] for a in c),
            default=1,
        )
        Lr = max(
            len(s) for b in ga_items for c in b["ga_roll_tokens"] for s in c
        )
        cand_cat = torch.zeros((B, C), dtype=torch.long)
        cand_valid = torch.zeros((B, C), dtype=torch.bool)
        alt_invalid = torch.zeros((B, C - 1), dtype=torch.bool)
        roll_tokens = torch.full((B, C, R, Lr), pad_id, dtype=torch.long)
        roll_first = torch.zeros((B, C, R), dtype=torch.long)
        roll_leaf = torch.zeros((B, C, R), dtype=torch.long)
        roll_valid = torch.zeros((B, C, R), dtype=torch.bool)
        roll_act = torch.zeros((B, C, R, H), dtype=torch.long)
        roll_act_mask = torch.zeros((B, C, R, H), dtype=torch.bool)
        Kc = max(
            (len(d) for b in ga_items for c in b["ga_roll_cf"] for r in c for d in r),
            default=0,
        )
        roll_cf = torch.zeros((B, C, R, H, max(Kc, 1)), dtype=torch.long)
        roll_cf_mask = torch.zeros((B, C, R, H, max(Kc, 1)), dtype=torch.bool)
        # 0 = pad, 1 = premature (parents unresolved), 2 = already resolved.
        roll_cf_kind = torch.zeros((B, C, R, H, max(Kc, 1)), dtype=torch.long)
        roll_spos = torch.zeros((B, C, R, H), dtype=torch.long)
        horizon = torch.ones(B, dtype=torch.long)
        for i, b in enumerate(batch):
            if "ga_t" not in b:
                continue
            cc = b["ga_cand_cat"]
            cand_cat[i, : len(cc)] = torch.tensor(cc)
            cand_valid[i, : len(cc)] = True
            inv = b["ga_alt_invalid"]
            if inv:
                alt_invalid[i, : len(inv)] = torch.tensor(inv)
            horizon[i] = b["ga_horizon"]
            for c in range(len(cc)):
                for r, seq in enumerate(b["ga_roll_tokens"][c]):
                    roll_tokens[i, c, r, : len(seq)] = torch.tensor(seq)
                    roll_first[i, c, r] = b["ga_roll_first"][c][r]
                    roll_leaf[i, c, r] = b["ga_roll_leaf"][c][r]
                    roll_valid[i, c, r] = True
                    ends = b["ga_roll_spos"][c][r]
                    if ends:
                        roll_spos[i, c, r, : len(ends)] = torch.tensor(ends)
                    acts = b["ga_roll_act"][c][r]
                    if acts:
                        roll_act[i, c, r, : len(acts)] = torch.tensor(acts)
                        roll_act_mask[i, c, r, : len(acts)] = True
                    if b["ga_roll_cf"] and b["ga_roll_cf"][c]:
                        for h, depth_cf in enumerate(b["ga_roll_cf"][c][r]):
                            if depth_cf and h < H:
                                roll_cf[i, c, r, h, : len(depth_cf)] = torch.tensor(depth_cf)
                                roll_cf_mask[i, c, r, h, : len(depth_cf)] = True
                                kinds = b["ga_roll_cf_kind"][c]
                                if kinds:
                                    roll_cf_kind[i, c, r, h, : len(depth_cf)] = (
                                        torch.tensor(kinds[r][h]))
        out.update(
            ga_cand_cat=cand_cat,
            ga_cand_valid=cand_valid,
            ga_alt_invalid=alt_invalid,
            ga_roll_tokens=roll_tokens,
            ga_roll_first=roll_first,
            ga_roll_leaf=roll_leaf,
            ga_roll_valid=roll_valid,
            ga_roll_act=roll_act,
            ga_roll_act_mask=roll_act_mask,
            ga_roll_cf=roll_cf,
            ga_roll_cf_mask=roll_cf_mask,
            ga_roll_cf_kind=roll_cf_kind,
            ga_roll_spos=roll_spos,
            ga_requested_horizon=horizon,
        )
    hl_items = [b for b in batch if "ga_hl_act" in b]
    if hl_items:
        Rl = max(len(b["ga_hl_act"]) for b in hl_items)
        Hl = max(
            (len(seq) for b in hl_items for seq in b["ga_hl_act"]), default=1
        )
        hl_act = torch.zeros((B, Rl, max(Hl, 1)), dtype=torch.long)
        hl_mask = torch.zeros((B, Rl, max(Hl, 1)), dtype=torch.bool)
        hl_h = torch.zeros(B, dtype=torch.long)
        for i, b in enumerate(batch):
            if "ga_hl_act" not in b:
                continue
            hl_h[i] = b["ga_hl_h"]
            for r, seq in enumerate(b["ga_hl_act"]):
                if seq:
                    hl_act[i, r, : len(seq)] = torch.tensor(seq)
                    hl_mask[i, r, : len(seq)] = True
        out.update(ga_hl_act=hl_act, ga_hl_act_mask=hl_mask, ga_hl_h=hl_h)
    return out


def build_block_attention(
    tokens: torch.Tensor,
    pad_id: int,
    main_len: torch.Tensor,
    anchor_pos: torch.Tensor,
    phrase_id: torch.Tensor,
) -> torch.Tensor:
    """Allowed-attention matrix ``[B, L, L]`` (True = may attend).

    Main-stream queries are plain causal.  Phrase-block queries see the
    main stream up to and including ``anchor_pos`` plus the earlier tokens
    of their own phrase.  Pads are never attended; rows with no allowed key
    fall back to position 0 (their outputs are never read).
    """
    B, L = tokens.shape
    device = tokens.device
    idx = torch.arange(L, device=device)
    q = idx.view(1, L, 1)
    k = idx.view(1, 1, L)
    valid_k = (tokens != pad_id).unsqueeze(1)
    causal = k <= q
    is_main_q = (q < main_len.view(B, 1, 1))
    main_allowed = causal & (k < main_len.view(B, 1, 1))
    same_phrase = phrase_id.unsqueeze(2) == phrase_id.unsqueeze(1)
    block_allowed = (k <= anchor_pos.view(B, 1, 1)) | (same_phrase & causal)
    allowed = torch.where(is_main_q, main_allowed, block_allowed) & valid_k
    dead = ~allowed.any(-1)
    allowed[..., 0] |= dead
    return allowed


class FreshEpochSampler(Sampler[int]):
    """Fresh problems in every epoch, optionally in groups.

    The datasets generate item ``i`` from ``(seed, i)``.  Epoch ``e`` therefore
    draws from the disjoint index block that starts at ``e * len(dataset)``,
    in an order that depends only on ``(seed, e)``.  With ``group > 1`` the
    sampler permutes groups of consecutive indices.  If the dataset enumerates
    the anchors of a trajectory (``anchors_per_problem``), a batch of
    ``k * group`` items then holds ``k`` complete trajectories.
    """

    def __init__(self, data_source, seed: int = 0, group: int = 1):
        self.data_source = data_source
        self.seed = int(seed)
        self.group = max(1, int(group))
        self.epoch = 0
        self.start = 0

    def __len__(self) -> int:
        return len(self.data_source) // self.group * self.group

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def set_start(self, samples: int) -> None:
        """Skip the samples already used when training resumes mid-epoch."""
        self.start = max(0, int(samples)) // self.group * self.group

    def __iter__(self):
        n = len(self.data_source) // self.group
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(n, generator=generator).tolist()
        offset = self.epoch * len(self.data_source)
        flat = [
            offset + g * self.group + j for g in order for j in range(self.group)
        ]
        return iter(flat[self.start:])
