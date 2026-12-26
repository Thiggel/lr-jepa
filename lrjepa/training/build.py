"""Build vocabulary, data, model and objective from a configuration."""

from __future__ import annotations

import random

import numpy as np
import torch
from omegaconf import OmegaConf

from lrjepa import objectives as O
from lrjepa.data.fsa_env import FSADataset, build_fsa_vocab
from lrjepa.data.igsm_env import IGSMDataset, build_igsm_vocab
from lrjepa.data.stream import StreamDataset
from lrjepa.models.world_model import LRJEPA

OBJECTIVES = {
    "latent_pred": O.LatentPrediction,
    "latent_rollout_pred": O.LatentRolloutPrediction,
    "counterfactual_state": O.CounterfactualStatePrediction,
    "latent_cf_rollout_pred": O.CFRolloutDynamics,
    "sigreg": O.SIGReg,
    "vicreg": O.VICReg,
    "td_value": O.TDValueEnergy,
    "geo_horizon_rank": O.GeoHorizonRank,
    "geo_advantage_mse": O.GeoAdvantageRegression,
    "energy_cf_feasibility_rank": O.EnergyCFFeasibilityRank,
    "hindsight_long_horizon_rank": O.HindsightLongHorizonRank,
    "mismatched_goal_rank": O.MismatchedGoalRank,
    "intent_prior_lm": O.IntentPriorLM,
    "observed_action_ldad": O.ObservedActionLDAD,
}
# Read by the data pipeline or the model, not by the objective itself.
_NOT_OBJECTIVE_ARGS = {"weight", "ks", "max_h", "detach_state"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def weight(cfg, name: str) -> float:
    section = cfg.objective.get(name)
    return 0.0 if section is None else float(section.weight)


def build_vocab(data_cfg):
    if data_cfg.name == "fsa":
        return build_fsa_vocab(data_cfg.vocab_depth_cap)
    if data_cfg.name == "igsm":
        return build_igsm_vocab(data_cfg.modulus)
    raise ValueError(f"unknown data setting: {data_cfg.name}")


def build_dataset(cfg, vocab, split: str) -> StreamDataset:
    d = cfg.data
    size, seed = ((d.train_size, d.train_seed) if split == "train"
                  else (d.val_size, d.val_seed))
    hindsight = cfg.objective.get("hindsight_long_horizon_rank") or {}
    shared = dict(
        geo_rank_k=d.geo_rank_k,
        geo_rank_horizon=max(d.geo_rank_horizons),
        geo_rank_horizons=list(d.geo_rank_horizons),
        geo_rank_rollout_for_h1=True,
        geo_rank_rollouts=d.geo_rank_rollouts,
        distractor_prob=d.distractor_prob,
        max_distractors=d.max_distractors,
        invalid_counterfactual_k=d.invalid_counterfactual_k,
        invalid_counterfactual_unresolved_only=d.invalid_counterfactual_unresolved_only,
        invalid_counterfactual_resolved_k=d.invalid_counterfactual_resolved_k,
        rollout_counterfactual_k=d.rollout_counterfactual_k,
        rollout_solution_prob=d.rollout_solution_prob,
        depth_uniform_anchors=d.depth_uniform_anchors,
        hindsight_long_rollout=weight(cfg, "hindsight_long_horizon_rank") > 0,
        hindsight_long_max=hindsight.get("max_h"),
        all_action_supervision=True,
    )
    if d.name == "fsa":
        base = FSADataset(
            vocab, size, seed, depth_range=tuple(d.depth_range),
            branching_factor=d.branching_factor,
            side_facts_per_step=d.side_facts_per_step,
            anchors_per_problem=d.anchors_per_problem, **shared)
    else:
        base = IGSMDataset(
            vocab, size, seed, modulus=d.modulus,
            n_vars_range=tuple(d.n_vars_range), leaf_prob=d.leaf_prob,
            steps_range=tuple(d.steps_range), **shared)
    return StreamDataset(base, lm_loss_on=cfg.model.lm_loss_on)


def build_model(cfg, vocab) -> LRJEPA:
    """The model computes a quantity only if an objective with weight uses it."""
    rollout = weight(cfg, "latent_rollout_pred") > 0
    return LRJEPA(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
        energy_cf_feasibility_rank=weight(cfg, "energy_cf_feasibility_rank") > 0,
        hindsight_long_horizon_rank=weight(cfg, "hindsight_long_horizon_rank") > 0,
        mismatched_goal_rank=weight(cfg, "mismatched_goal_rank") > 0,
        observed_action_ldad=weight(cfg, "observed_action_ldad") > 0,
        latent_rollout_ks=tuple(cfg.objective.latent_rollout_pred.ks) if rollout else (),
        cf_rollout_prediction=weight(cfg, "latent_cf_rollout_pred") > 0,
        lm_detach_state=bool(cfg.objective.intent_prior_lm.detach_state),
        **OmegaConf.to_container(cfg.model, resolve=True),
    )


def build_objective(cfg, model) -> O.CompositeObjective:
    unknown = set(cfg.objective) - set(OBJECTIVES)
    if unknown:
        raise ValueError(f"unknown objectives: {sorted(unknown)}")
    terms, weights = {}, {}
    for name, cls in OBJECTIVES.items():
        w = weight(cfg, name)
        if w == 0:
            continue
        section = OmegaConf.to_container(cfg.objective[name], resolve=True)
        terms[name] = cls(**{k: v for k, v in section.items()
                             if k not in _NOT_OBJECTIVE_ARGS})
        weights[name] = w
    if "td_value" in terms:
        terms["td_value"].bind(model)
    return O.CompositeObjective(terms, weights)


def load_checkpoint(path, device="cpu"):
    """Return ``(model, vocab, cfg)`` of a training checkpoint."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(state["cfg"])
    cfg.model.init_from_lm = None  # the weights are in the checkpoint
    vocab = build_vocab(cfg.data)
    model = build_model(cfg, vocab)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), vocab, cfg
