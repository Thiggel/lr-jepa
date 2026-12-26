"""Container for everything the training objectives read."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class JEPAOutputs:
    """Latent states of a batch of trajectories with ``T`` reasoning steps.

    ``s0`` [B, D] is the encoded problem, ``step_states`` [B, T, D] are the states
    after each step and ``prev_states`` the states before them. ``step_states_tgt``
    are the prediction targets for ``preds``. ``step_mask`` [B, T] marks real steps.
    Tensors that only one objective needs are stored in ``extras``.
    """

    s0: torch.Tensor
    step_states: torch.Tensor
    prev_states: torch.Tensor
    step_states_tgt: torch.Tensor
    actions: torch.Tensor
    preds: torch.Tensor
    step_mask: torch.Tensor
    extras: dict = field(default_factory=dict)
