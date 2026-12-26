"""Ranking losses for the energy head."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lrjepa.objectives.base import Objective, masked_mean


def _geometric_rank_loss(
    energy: torch.Tensor,
    label: torch.Tensor,
    valid: torch.Tensor,
    *,
    kind: str,
    margin: float,
    label_gap: float,
    temperature: float,
    teacher_temperature: float,
) -> torch.Tensor:
    """Rank energies against goal distances (lower is better for both).

    ``logistic`` with temperature 0.3 is the variant used in the paper. Pairs
    with label differences of at most ``label_gap`` are ignored.
    """
    if kind not in {"hinge", "logistic", "soft_pairwise", "listwise"}:
        raise ValueError(f"unknown geometric ranking loss: {kind}")
    if temperature <= 0 or teacher_temperature <= 0:
        raise ValueError("ranking temperatures must be positive")
    valid = valid & torch.isfinite(label)
    safe_label = label.detach().masked_fill(~valid, 0.0)
    count = energy.shape[-1]
    if kind == "listwise":
        row_valid = valid.sum(-1) >= 2
        if not row_valid.any():
            return energy.sum() * 0.0
        student_logits = (-energy / temperature).masked_fill(~valid, -1e9)
        teacher_logits = (
            -safe_label / teacher_temperature
        ).masked_fill(~valid, -1e9)
        teacher = torch.softmax(teacher_logits, dim=-1)
        cross_entropy = -(
            teacher * torch.log_softmax(student_logits, dim=-1)
        ).sum(-1)
        return cross_entropy[row_valid].mean()

    upper = torch.triu(
        torch.ones(count, count, dtype=torch.bool, device=energy.device),
        diagonal=1,
    )
    pair_valid = valid.unsqueeze(2) & valid.unsqueeze(1) & upper.unsqueeze(0)
    label_i = safe_label.unsqueeze(2)
    label_j = safe_label.unsqueeze(1)
    energy_i = energy.unsqueeze(2)
    energy_j = energy.unsqueeze(1)

    if kind == "soft_pairwise":
        target = torch.sigmoid(
            (label_j - label_i) / teacher_temperature
        )
        logits = (energy_j - energy_i) / temperature
        loss = F.binary_cross_entropy_with_logits(
            logits, target, reduction="none"
        )
        return loss[pair_valid].sum() / pair_valid.sum().clamp(min=1)

    better_i = (label_i + label_gap < label_j) & pair_valid
    better_j = (label_j + label_gap < label_i) & pair_valid
    signed_difference = torch.where(
        better_i, energy_i - energy_j, energy_j - energy_i
    )
    ordered = better_i | better_j
    if kind == "hinge":
        loss = F.relu(margin + signed_difference)
    else:
        loss = F.softplus(signed_difference / temperature)
    return loss[ordered].sum() / ordered.sum().clamp(min=1)


class GeoAdvantageRank(Objective):
    """One-step ranking of candidate actions by the distance to the goal.

    The label of an action is the distance between its encoded true outcome
    and the encoded terminal state of the trajectory, so no symbolic
    annotation is used.
    """

    def __init__(
        self,
        margin: float = 0.5,
        label_gap: float = 0.02,
        kind: str = "hinge",
        temperature: float = 0.3,
        teacher_temperature: float = 0.1,
    ):
        super().__init__()
        self.margin = margin
        self.label_gap = label_gap
        self.kind = kind
        self.temperature = temperature
        self.teacher_temperature = teacher_temperature

    def forward(self, out, batch: dict) -> torch.Tensor:
        if "ga_energy" not in out.extras:
            return out.step_states.sum() * 0.0
        return _geometric_rank_loss(
            out.extras["ga_energy"],
            out.extras["ga_label"],
            out.extras["ga_valid"],
            kind=self.kind,
            margin=self.margin,
            label_gap=self.label_gap,
            temperature=self.temperature,
            teacher_temperature=self.teacher_temperature,
        )


class GeoAdvantageRegression(Objective):
    """Regress energy differences onto differences of goal distance.

    Pairwise differences remove offsets that are specific to a state while
    they keep the magnitudes that a ranking loss discards.
    """

    def __init__(self, target_scale: float = 1.0):
        super().__init__()
        if target_scale <= 0:
            raise ValueError("target_scale must be positive")
        self.target_scale = float(target_scale)

    def forward(self, out, batch: dict) -> torch.Tensor:
        if "ga_energy" not in out.extras:
            return out.step_states.sum() * 0.0
        energy = out.extras["ga_energy"]
        valid = out.extras["ga_valid"]
        # Padded candidates have infinite distances. They are set to zero before
        # the differences are formed, since masking afterwards leaves NaNs.
        distance = out.extras["ga_label"].detach().masked_fill(~valid, 0.0)
        count = energy.shape[1]
        upper = torch.triu(
            torch.ones(count, count, dtype=torch.bool, device=energy.device),
            diagonal=1,
        )
        pair_valid = (
            valid.unsqueeze(2) & valid.unsqueeze(1) & upper.unsqueeze(0)
        )
        predicted_advantage = energy.unsqueeze(1) - energy.unsqueeze(2)
        target_advantage = self.target_scale * (
            distance.unsqueeze(1) - distance.unsqueeze(2)
        )
        squared_error = (predicted_advantage - target_advantage).square()
        return squared_error[pair_valid].sum() / pair_valid.sum().clamp(min=1)


class GeoHorizonRank(GeoAdvantageRank):
    """Rank imagined endpoints that share the same root and horizon.

    Energies have shape [B, C, R, H]: candidate actions, sampled
    continuations, horizons. Horizons are ranked separately and averaged,
    because a comparison across horizons mostly measures trajectory length.
    """

    def forward(self, out, batch: dict) -> torch.Tensor:
        if "ga_horizon_energy" not in out.extras:
            return out.step_states.sum() * 0.0
        energy = out.extras["ga_horizon_energy"]
        label = out.extras["ga_horizon_label"]
        valid = out.extras["ga_horizon_valid"]

        def rank(e, y, mask):
            return _geometric_rank_loss(
                e.flatten(1),
                y.flatten(1),
                mask.flatten(1),
                kind=self.kind,
                margin=self.margin,
                label_gap=self.label_gap,
                temperature=self.temperature,
                teacher_temperature=self.teacher_temperature,
            )

        if energy.ndim == 4:
            return torch.stack([
                rank(energy[..., depth], label[..., depth], valid[..., depth])
                for depth in range(energy.shape[-1])
            ]).mean()
        return rank(energy, label, valid)


class EnergyCFFeasibilityRank(Objective):
    """The executed action must have lower energy than its alternatives.

    Both energies are evaluated on one-step predictions from the same state.
    The label is which action was executed in the trajectory.
    """

    def forward(self, out, batch: dict) -> torch.Tensor:
        e_exec = out.extras.get("energy_cf_exec")
        if e_exec is None:
            return out.step_states.sum() * 0.0
        e_alt = out.extras["energy_cf_alt"]  # [B, K]
        pair_loss = F.softplus(e_exec.unsqueeze(-1) - e_alt)
        return masked_mean(pair_loss, out.extras["energy_cf_valid"].float())


class HindsightLongHorizonRank(Objective):
    """Rank the executed continuation above random ones over long horizons.

    The horizon is drawn uniformly up to the remaining length of the
    trajectory, and the goal is the state that the trajectory itself reached.
    """

    def forward(self, out, batch: dict) -> torch.Tensor:
        e_obs = out.extras.get("energy_hl_obs")
        if e_obs is None:
            return out.step_states.sum() * 0.0
        e_neg = out.extras["energy_hl_neg"]      # [B, R]
        valid = out.extras["energy_hl_valid"]    # [B, R]
        pair_loss = F.softplus(e_obs.unsqueeze(-1) - e_neg)
        with torch.no_grad():
            ordered = (e_obs.unsqueeze(-1) < e_neg) & valid
            out.extras["diag_energy_hl_acc"] = (
                ordered.sum().float() / valid.sum().clamp(min=1)
            )
            out.extras["diag_energy_hl_pairs"] = valid.sum().float()
        return masked_mean(pair_loss, valid.float())


class MismatchedGoalRank(Objective):
    """A transition must have lower energy for its own goal.

    The same transition is scored with the initial state of its own problem
    and with that of another problem in the batch.
    """

    def forward(self, out, batch: dict) -> torch.Tensor:
        e_own = out.extras.get("energy_goal_own")
        if e_own is None:
            return out.step_states.sum() * 0.0
        e_mis = out.extras["energy_goal_mis"]    # [B, T]
        valid = out.step_mask.float()
        pair_loss = F.softplus(e_own - e_mis)
        with torch.no_grad():
            ordered = (e_own < e_mis) & out.step_mask
            out.extras["diag_energy_goal_acc"] = (
                ordered.sum().float() / valid.sum().clamp(min=1)
            )
        return masked_mean(pair_loss, valid)
