"""Closed-loop planning evaluation of a trained LR-JEPA checkpoint.

At every step the policy chooses one of the currently feasible actions, the
environment executes it, and the written consequence joins the history. An
episode ends when the question is answered or after ``cap_mult`` times the
necessary number of steps. The two reference policies pick a random and the
first feasible action on the same problems.

Example::

    python -m lrjepa.planning.evaluate --ckpt runs/fsa_lrjepa/last.pt \\
        --scorer goal_distance --search icem --depth 1 \\
        --steps 11 16 --n-episodes 200 --out results/fsa_ood.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from lrjepa.data.problems import add_problem_arguments, build_problems
from lrjepa.planning.episodes import reference_episode, summarize
from lrjepa.planning.planner import AGGREGATES, SCORERS, SEARCHES, Planner
from lrjepa.training.build import load_checkpoint, seed_everything


def evaluate(policy, problems, args) -> dict:
    """Run ``policy(problem, seed)`` and the reference policies.

    ``policy`` may be ``None`` to evaluate the reference policies only.
    """
    episodes = {"policy": [], "random": [], "first_feasible": []}
    for i in range(args.episode_start, args.episode_start + args.n_episodes):
        problem, _ = problems.problem(i)
        if policy is not None:
            episodes["policy"].append(policy(problem, args.seed + i))
        episodes["random"].append(
            reference_episode(problem, "random", random.Random(f"{args.seed}:{i}"),
                              args.cap_mult))
        episodes["first_feasible"].append(
            reference_episode(problem, "first", random.Random(0), args.cap_mult))
    if policy is None:
        del episodes["policy"]
    return {
        "summary": {name: summarize(rows) for name, rows in episodes.items()},
        "episodes": episodes,
    }


def write_result(result: dict, args) -> None:
    result["arguments"] = {k: v for k, v in vars(args).items()}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    for name, row in result["summary"].items():
        budgets = "  ".join(f"{b}x {v:.3f}" for b, v in row["accuracy_at_budget"].items())
        print(f"{name:>15}: accuracy at budget  {budgets}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out", required=True, help="result file (JSON)")
    add_problem_arguments(parser)
    group = parser.add_argument_group("planner")
    group.add_argument("--scorer", choices=SCORERS, default="energy",
                       help="energy head, or latent distance to the goal state")
    group.add_argument("--search", choices=SEARCHES, default="beam")
    group.add_argument("--depth", type=int, default=1,
                       help="number of imagined actions")
    group.add_argument("--aggregate", choices=AGGREGATES, default="mean_prefix",
                       help="score of a plan: mean over its prefixes, its endpoint, or the "
                            "standardised and discounted sum described in the README")
    group.add_argument("--discount", type=float, default=0.8,
                       help="weight ratio of successive depths for --aggregate lookahead")
    group.add_argument("--beam-size", type=int, default=64)
    group.add_argument("--branch", type=int, default=4)
    group.add_argument("--population", type=int, default=128)
    group.add_argument("--iterations", type=int, default=3)
    group.add_argument("--cap-mult", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    seed_everything(args.seed)
    model, vocab, cfg = load_checkpoint(args.ckpt, args.device)
    planner = Planner(
        model, vocab, torch.device(args.device), max_len=cfg.model.max_len,
        scorer=args.scorer, search=args.search, depth=args.depth,
        aggregate=args.aggregate, beam_size=args.beam_size, branch=args.branch,
        population=args.population, iterations=args.iterations,
        cap_mult=args.cap_mult, discount=args.discount)
    problems = build_problems(args, cfg.data, vocab)
    device_type = torch.device(args.device).type
    with torch.inference_mode(), torch.autocast(
            device_type, dtype=torch.bfloat16, enabled=device_type == "cuda"):
        result = evaluate(planner.plan_episode, problems, args)
    result["compute"] = planner.counter.report()
    write_result(result, args)


if __name__ == "__main__":
    main()
