"""Latent prediction losses."""

from __future__ import annotations

import torch

from lrjepa.objectives.base import Objective, latent_distance, masked_mean


class LatentPrediction(Objective):
    """One-step prediction of the executed action's next state."""

    def __init__(self, kind: str = "smooth_l1", norm_targets: bool = True):
        super().__init__()
        self.kind, self.norm_targets = kind, norm_targets

    def forward(self, out, batch: dict) -> torch.Tensor:
        d = latent_distance(out.preds, out.step_states_tgt, self.kind, self.norm_targets)
        return masked_mean(d, out.step_mask.float())


class LatentRolloutPrediction(Objective):
    """Open-loop prediction k steps ahead, averaged over the configured k."""

    def __init__(self, kind: str = "smooth_l1", norm_targets: bool = True):
        super().__init__()
        self.kind, self.norm_targets = kind, norm_targets

    def forward(self, out, batch: dict) -> torch.Tensor:
        pred = out.extras.get("rollout_preds")
        if pred is None:
            return out.preds.sum() * 0.0
        target = out.extras["rollout_targets"]
        mask = out.extras["rollout_valid"].float()
        d = latent_distance(pred, target, self.kind, self.norm_targets)
        per_k = []
        for i, k in enumerate(out.extras["rollout_ks"]):
            lk = masked_mean(d[:, :, i], mask[:, :, i])
            out.extras[f"diag_latent_rollout_pred_k{k}"] = lk.detach()
            per_k.append(lk)
        return torch.stack(per_k).mean()


class CounterfactualStatePrediction(Objective):
    """One-step prediction of the true next state of alternative actions.

    The target is the encoded text of the outcome that the environment returns
    for the alternative action. No label of action quality is involved.
    """

    def __init__(self, kind: str = "smooth_l1", norm_targets: bool = True):
        super().__init__()
        self.kind = kind
        self.norm_targets = norm_targets

    def forward(self, out, batch: dict) -> torch.Tensor:
        if "ga_cf_pred" not in out.extras:
            return out.preds.sum() * 0.0
        distance = latent_distance(
            out.extras["ga_cf_pred"],
            out.extras["ga_cf_target"],
            self.kind,
            self.norm_targets,
        )
        return masked_mean(
            distance, out.extras["ga_cf_valid"].float()
        )


class CFRolloutDynamics(Objective):
    """Prediction along counterfactual rollouts, at every depth."""

    def forward(self, out, batch):
        if "cf_roll_pred" not in out.extras:
            return out.preds.sum() * 0.0
        d = latent_distance(
            out.extras["cf_roll_pred"], out.extras["cf_roll_tgt"],
            "smooth_l1", True,
        )
        return masked_mean(d, out.extras["cf_roll_valid"].float())
