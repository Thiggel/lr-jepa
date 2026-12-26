"""Write generated problems with their shortest solutions as JSON lines.

Training and evaluation sample their problems on the fly from the same
generators, so this script is only needed to use the problems elsewhere.

Example::

    python -m lrjepa.data.generate --data igsm --steps 10 15 --n-vars 20 32 \\
        --n-episodes 1000 --out data/igsm_long.jsonl

Fields of a line:

``prompt``
    Sentences of the problem in their shuffled order, the question last.
``actions``
    Text of every action the problem offers, necessary or not.
``solution``
    The necessary actions in an executable order, each with the sentence the
    environment returns and the actions that are feasible before the step.
``answer``
    Value of the queried variable (iGSM) or proved attribute (FSA).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lrjepa.data.problems import (
    add_problem_arguments,
    build_problems,
    load_data_config,
)
from lrjepa.training.build import build_vocab


def shortest_solution(problem) -> list[dict]:
    """Execute the necessary actions in the first feasible order."""
    env = problem.make_env()
    necessary = set(problem.necessary)
    steps = []
    while not env.solved:
        feasible = env.feasible_actions()
        action = next(a for a in feasible if a in necessary)
        texts = [env.action_text(a) for a in feasible]
        steps.append({
            "action": env.action_text(action),
            "consequence": env.step(action),
            "feasible_actions": texts,
        })
    return steps


def problem_record(problem, index: int) -> dict:
    env = problem.make_env()
    return {
        "index": index,
        "prompt": list(problem.prompt_sentences),
        "actions": [env.action_text(a) for a in problem.action_order],
        "n_necessary": len(problem.necessary),
        "solution": shortest_solution(problem),
        "answer": problem.answer,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", choices=("fsa", "igsm"), required=True)
    parser.add_argument("--out", required=True)
    add_problem_arguments(parser)
    args = parser.parse_args()

    data_cfg = load_data_config(args.data)
    problems = build_problems(args, data_cfg, build_vocab(data_cfg))
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for i in range(args.episode_start, args.episode_start + args.n_episodes):
            problem, _ = problems.problem(i)
            f.write(json.dumps(problem_record(problem, i)) + "\n")
    print(f"wrote {args.n_episodes} problems to {path}")


if __name__ == "__main__":
    main()
