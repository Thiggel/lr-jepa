"""Compare imagined with encoded consequences for the first action of a problem.

The script scores two states for every feasible action, and a lower score is
better:

* the state that the predictor imagines for the action, and
* the state that the encoder returns once the environment has written down the
  true consequence of the action.

The second score needs no predictor, but one call of the environment and of the
encoder per action. The score is the energy head of the model or the distance to
the goal state. Example::

    python examples/one_step_lookahead.py --ckpt runs/fsa_lrjepa_td-s0/last.pt
"""

import argparse

import torch

from lrjepa.data.problems import add_problem_arguments, build_problems
from lrjepa.planning.planner import goal_distance
from lrjepa.training.build import load_checkpoint


@torch.no_grad()
def lookahead(model, vocab, problem, device, scorer="energy"):
    """Scores of all feasible first actions, imagined and encoded."""
    env = problem.make_env()
    history = [t for s in problem.prompt_sentences for t in vocab.encode(s)]
    actions = list(env.feasible_actions())
    phrases = [vocab.encode(env.action_text(a)) for a in actions]

    def state(tokens):
        """The state of a text is the hidden vector of its last token."""
        return model.encode(torch.tensor([tokens], device=device))[0, -1]

    # With the predictor: all actions in one batch, without the environment.
    root = state(history).expand(len(actions), -1)
    codes = model.encode_candidates_in_context(history, phrases, device)[:, None]
    mask = torch.ones(len(actions), 1, dtype=torch.bool, device=device)
    no_past = root[:, None][:, :0]
    imagined = model.imagine(root, codes, mask, root[:, None], no_past)

    # Without the predictor: execute every action and encode its consequence.
    encoded = []
    for action, phrase in zip(actions, phrases):
        outcome = problem.make_env().step(action)
        encoded.append(state(history + phrase + vocab.encode(outcome)))

    encoded = torch.stack(encoded)

    if scorer == "energy":
        # The energy head sees the current, the reached and the initial state.
        return (actions, model.energy(root, imagined, root),
                model.energy(root, encoded, root))
    # A goal is the state after a step that solves the problem.
    goals = torch.stack([
        state(history + vocab.encode(action) + vocab.encode(outcome))
        for action, outcome in problem.solving_steps()])
    return actions, goal_distance(imagined, goals), goal_distance(encoded, goals)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ckpt", required=True)
    add_problem_arguments(parser)
    parser.set_defaults(n_episodes=1)
    parser.add_argument("--scorer", choices=["energy", "goal_distance"],
                        default="energy")
    parser.add_argument("--device",
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    model, vocab, cfg = load_checkpoint(args.ckpt, args.device)
    problems = build_problems(args, cfg.data, vocab)
    for i in range(args.episode_start, args.episode_start + args.n_episodes):
        problem, _ = problems.problem(i)
        env = problem.make_env()
        print(f"problem {i}: {len(problem.necessary)} necessary steps")
        print(f"{'imagined':>10} {'encoded':>10}  necessary  action")
        scores = lookahead(model, vocab, problem, args.device, args.scorer)
        for action, a, b in zip(*scores):
            needed = "yes" if action in problem.necessary else "no"
            print(f"{a.item():10.4f} {b.item():10.4f}  {needed:>9}  {env.action_text(action)}")


if __name__ == "__main__":
    main()
