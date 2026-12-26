"""The problem generators and the environments."""

import argparse
import random

import pytest

from lrjepa.data.generate import problem_record
from lrjepa.data.problems import add_problem_arguments, build_problems


def problems(data, *argv):
    cfg, vocab = data
    parser = argparse.ArgumentParser()
    add_problem_arguments(parser)
    return build_problems(parser.parse_args(["--n-episodes", "8", *argv]), cfg, vocab)


def test_generation_is_deterministic(data):
    first, again = problems(data), problems(data)
    other = problems(data, "--problem-seed", "3")
    records = [problem_record(first.problem(i)[0], i) for i in range(4)]
    assert records == [problem_record(again.problem(i)[0], i) for i in range(4)]
    assert records != [problem_record(other.problem(i)[0], i) for i in range(4)]


def test_necessary_actions_solve_the_problem(data):
    dataset = problems(data)
    for i in range(8):
        problem = dataset.problem(i)[0]
        record = problem_record(problem, i)
        assert len(record["solution"]) == record["n_necessary"]
        for step in record["solution"]:
            assert step["action"] in step["feasible_actions"]
        # No necessary action can be left out.
        for skipped in problem.necessary:
            env = problem.make_env()
            while (actions := [a for a in env.feasible_actions() if a != skipped]):
                env.step(actions[0])
            assert not env.solved


def test_number_of_steps_follows_the_requested_range(data):
    cfg, _ = data
    for i in range(8):
        n = len(problems(data).problem(i)[0].necessary)
        low, high = cfg.depth_range if cfg.name == "fsa" else cfg.steps_range
        if cfg.name == "fsa":  # a proof through L layers has 2L - 1 steps
            low, high = 2 * low - 1, 2 * high - 1
        assert low <= n <= high


def test_random_policy_solves_every_problem_without_a_budget(data):
    dataset, rng = problems(data), random.Random(0)
    for i in range(8):
        env = dataset.problem(i)[0].make_env()
        while not env.solved:
            env.step(rng.choice(env.feasible_actions()))


def test_infeasible_actions_do_not_change_the_state(data):
    problem = problems(data).problem(0)[0]
    env = problem.make_env()
    feasible = env.feasible_actions()
    infeasible = next(a for a in problem.action_order if a not in feasible)
    with pytest.raises((ValueError, AssertionError, KeyError)):
        env.step(infeasible)
    env.step_or_invalid(infeasible)
    assert env.feasible_actions() == feasible and not env.solved


def test_all_text_is_in_the_vocabulary(data):
    _, vocab = data
    dataset = problems(data)
    for i in range(8):
        record = problem_record(dataset.problem(i)[0], i)
        texts = record["prompt"] + record["actions"]
        texts += [s["consequence"] for s in record["solution"]]
        for text in texts:
            assert vocab.token_to_id[vocab.UNK] not in vocab.encode(text), text
