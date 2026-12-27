import argparse
import random

import torch

from lrjepa.data.problems import add_problem_arguments, build_problems
from lrjepa.planning.planner import Planner


def test_lookahead_score():
    planner = Planner(torch.nn.Identity(), None, torch.device("cpu"), 8,
                      aggregate="lookahead", depth=3, discount=0.5)
    scores = torch.tensor([[1.0, 4.0, 2.0], [3.0, 2.0, 6.0]])
    # both rows are +-1/sqrt(2) at every depth after standardisation
    z = 0.5 ** 0.5
    expected = torch.tensor([-z + (z - 0.5 * z) / 1.5, z + (-z + 0.5 * z) / 1.5])
    assert torch.allclose(planner._lookahead(scores), expected, atol=1e-4)


def test_walks_are_feasible(data):
    cfg, vocab = data
    parser = argparse.ArgumentParser()
    add_problem_arguments(parser)
    args = parser.parse_args(["--n-episodes", "1"])
    problem, _ = build_problems(args, cfg, vocab).problem(0)
    env = problem.make_env()
    roots = list(env.feasible_actions())
    planner = Planner(torch.nn.Identity(), vocab, torch.device("cpu"), 8,
                      search="walks", depth=3, population=32)
    planner._score = lambda sequences, ctx: torch.zeros(len(sequences))
    walks, _ = planner._walks(roots, {"env": env}, random.Random(0))
    assert {walk[0] for walk in walks} == set(roots)
    assert len({len(walk) for walk in walks}) == 1
    for walk in walks:
        copy = env.clone()
        for action in walk:
            assert action in list(copy.feasible_actions())
            copy.step(action)
    assert list(env.feasible_actions()) == roots
