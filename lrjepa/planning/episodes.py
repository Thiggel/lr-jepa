"""Reference policies and episode statistics."""

from __future__ import annotations

import math
import random

BUDGETS = (1.0, 1.25, 1.5, 2.0, 3.0, 4.0)


def step_limit(problem, factor: float) -> int:
    """Maximum number of steps of an episode."""
    return math.ceil(factor * len(problem.necessary))


def episode_record(problem, env, steps: int, distractors: int) -> dict:
    return {
        "solved": bool(env.solved),
        "steps": steps,
        "necessary": len(problem.necessary),
        "n_distractor": distractors,
    }


def reference_episode(problem, policy: str, rng: random.Random,
                      cap_mult: float = 4.0) -> dict:
    """Episode of the ``random`` or the ``first`` feasible action policy."""
    env = problem.make_env()
    limit = step_limit(problem, cap_mult)
    steps = distractors = 0
    while not env.solved and steps < limit:
        actions = env.feasible_actions()
        if not actions:
            break
        action = rng.choice(actions) if policy == "random" else actions[0]
        distractors += int(action not in problem.necessary)
        env.step(action)
        steps += 1
    return episode_record(problem, env, steps, distractors)


def accuracy_at_budget(episodes: list[dict], budget: float) -> float:
    """Fraction of all episodes solved within ``budget`` times the necessary steps."""
    solved = sum(
        e["solved"] and e["steps"] <= budget * e["necessary"] + 1e-9
        for e in episodes
    )
    return solved / max(len(episodes), 1)


def summarize(episodes: list[dict]) -> dict:
    n = max(len(episodes), 1)
    ratios = sorted(e["steps"] / e["necessary"] for e in episodes if e["solved"])
    steps = sum(e["steps"] for e in episodes)
    return {
        "n_episodes": len(episodes),
        "accuracy_at_budget": {
            f"{b:g}": accuracy_at_budget(episodes, b) for b in BUDGETS
        },
        "solved": len(ratios) / n,
        "mean_steps": steps / n,
        "mean_necessary": sum(e["necessary"] for e in episodes) / n,
        "solved_steps_over_necessary":
            sum(ratios) / len(ratios) if ratios else float("nan"),
        "distractor_rate": sum(e["n_distractor"] for e in episodes) / max(steps, 1),
    }
