"""Accuracy at a step budget."""

from lrjepa.planning.episodes import accuracy_at_budget, summarize


def episode(solved, steps, necessary=10):
    return dict(solved=solved, steps=steps, necessary=necessary, n_distractor=0)


def test_accuracy_counts_all_problems():
    episodes = [episode(True, 10), episode(True, 15), episode(True, 40),
                episode(False, 40)]
    assert accuracy_at_budget(episodes, 1.0) == 0.25
    assert accuracy_at_budget(episodes, 1.5) == 0.5
    assert accuracy_at_budget(episodes, 4.0) == 0.75
    assert summarize(episodes)["solved"] == 0.75


def test_no_episodes():
    assert accuracy_at_budget([], 1.0) == 0.0
