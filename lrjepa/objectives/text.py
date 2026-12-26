"""Text reconstruction losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from lrjepa.objectives.base import Objective, masked_mean


class IntentPriorLM(Objective):
    """Next-token cross-entropy on the solution text.

    ``lm_mask`` marks the target positions in the unshifted input sequence.
    """

    def forward(self, out, batch: dict) -> torch.Tensor:
        logits = out.extras.get("lm_logits")
        if logits is None:
            return out.step_states.sum() * 0.0
        tokens = out.extras["lm_tokens"]
        mask = out.extras["lm_mask"]
        pad_id = int(batch.get("pad_id", 0))
        logits = logits[:, :-1]
        tgt = tokens[:, 1:]
        m = mask[:, 1:] & (tgt != pad_id)
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]).float(), tgt.reshape(-1),
            reduction="none",
        ).reshape(tgt.shape)
        return (ce * m).sum() / m.sum().clamp(min=1)


class ObservedActionLDAD(Objective):
    """Decode the text of the executed action from the state change.

    The loss is the token cross-entropy of the decoder output that the model
    computes from the difference of consecutive states.
    """

    def forward(self, out, batch: dict) -> torch.Tensor:
        logits = out.extras.get("observed_action_logits")
        if logits is None:
            return out.step_states.sum() * 0.0
        target = batch["action_tokens"]
        L = min(logits.shape[-2], target.shape[-1])
        logits = logits[..., :L, :]
        target = target[..., :L]
        token_loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target.reshape(-1), reduction="none",
        ).reshape_as(target)
        # Token id 0 is padding.
        mask = out.step_mask.unsqueeze(-1) & (target != 0)
        return masked_mean(token_loss, mask.float())
