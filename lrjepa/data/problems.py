"""Problem sets of both domains, configured from the command line."""

from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from lrjepa.data.fsa_env import FSADataset
from lrjepa.data.igsm_env import IGSMDataset

DATA_CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "data"


def load_data_config(name: str):
    """Configuration of the problem distribution, ``configs/data/<name>.yaml``."""
    return OmegaConf.load(DATA_CONFIGS / f"{name}.yaml")


def add_problem_arguments(parser: argparse.ArgumentParser) -> None:
    group = parser.add_argument_group("problems (default: the training distribution)")
    group.add_argument("--steps", type=int, nargs=2, metavar=("LOW", "HIGH"),
                       help="FSA: proof layers; iGSM: necessary steps (both ends "
                            "included; ranges far above the default need a "
                            "larger --n-vars)")
    group.add_argument("--branching-factor", type=int, help="FSA only")
    group.add_argument("--side-facts", type=int, help="FSA only")
    group.add_argument("--n-vars", type=int, nargs=2, metavar=("LOW", "HIGH"),
                       help="iGSM only: number of variables of a problem")
    group.add_argument("--leaf-prob", type=float, help="iGSM only")
    group.add_argument("--n-episodes", type=int, default=200)
    group.add_argument("--episode-start", type=int, default=0,
                       help="index of the first problem, to split a run into shards")
    group.add_argument("--problem-seed", type=int, default=2,
                       help="seed of the problem set (training uses seed 1)")


def build_problems(args, data_cfg, vocab):
    """Problem set of an evaluation; ``problem(i)`` returns the i-th problem."""
    size = args.episode_start + args.n_episodes
    if data_cfg.name == "fsa":
        def override(value, name):
            return data_cfg[name] if value is None else value

        return FSADataset(
            vocab, size, args.problem_seed,
            depth_range=tuple(args.steps or data_cfg.depth_range),
            branching_factor=override(args.branching_factor, "branching_factor"),
            side_facts_per_step=override(args.side_facts, "side_facts_per_step"),
            all_action_supervision=True)
    strict = (dict(strict_steps_range=True, sample_max_tries=5000)
              if args.n_vars or args.steps else {})
    return IGSMDataset(
        vocab, size, args.problem_seed, modulus=data_cfg.modulus,
        n_vars_range=tuple(args.n_vars or data_cfg.n_vars_range),
        leaf_prob=data_cfg.leaf_prob if args.leaf_prob is None else args.leaf_prob,
        steps_range=tuple(args.steps or data_cfg.steps_range),
        distractor_prob=0.0, max_distractors=data_cfg.max_distractors,
        all_action_supervision=True, **strict)
