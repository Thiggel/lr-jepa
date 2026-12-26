"""Energy and state-value heads on a frozen token-level language model.

A state is the hidden state of the language model at the last token of the
history. An imagined state is obtained by appending the text of the candidate
actions to the history, since the language model has no latent predictor. With
``--with-consequences`` the true consequence of every action is appended as
well, which is information that the world model has to predict.

``energy``  scores (current, imagined, initial) states and is trained with the
            pairwise logistic ranking loss of the world model's ranking head on
            the counterfactual actions of the FSA task.
``value``   regresses the number of remaining necessary steps from (imagined,
            initial) states along feasible action sequences.

    python -m lrjepa.baselines.frozen_lm_heads train --lm runs/lm/best.pt \
        --head energy --out runs/lm_energy
    python -m lrjepa.baselines.frozen_lm_heads eval --ckpt runs/lm_energy/head.pt \
        --depth 4 --out results/lm_energy_d4.json
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from lrjepa.baselines.common import pad
from lrjepa.baselines.token_lm import load_lm
from lrjepa.data.fsa_env import FSADataset
from lrjepa.data.problems import add_problem_arguments, build_problems
from lrjepa.planning.compute import ComputeCounter
from lrjepa.planning.episodes import episode_record, step_limit
from lrjepa.planning.evaluate import evaluate, write_result
from lrjepa.training.build import seed_everything


class EnergyHead(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(3 * d_model), nn.Linear(3 * d_model, 2 * d_model),
            nn.GELU(), nn.Linear(2 * d_model, 1))

    def forward(self, root, state, initial):
        return self.net(torch.cat([root, state, initial], -1)).squeeze(-1)


class ValueHead(nn.Module):
    """Remaining necessary steps; does not depend on the current state."""

    def __init__(self, d_model: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(2 * d_model), nn.Linear(2 * d_model, 2 * d_model),
            nn.GELU(), nn.Linear(2 * d_model, 1))

    def forward(self, root, state, initial):
        return self.net(torch.cat([state, initial], -1)).squeeze(-1)


HEADS = {"energy": EnergyHead, "value": ValueHead}


@torch.no_grad()
def last_states(model, sequences, pad_id, device, max_len, chunk=24, counter=None):
    """Hidden state at the last token of every sequence, [N, d]."""
    states = []
    for i in range(0, len(sequences), chunk):
        part = [s[-max_len:] for s in sequences[i:i + chunk]]
        tokens = pad(part, pad_id, device)
        if counter is not None:
            counter.backbone(*tokens.shape)
        last = torch.tensor([len(s) - 1 for s in part], device=device)
        hidden = model.hidden(tokens)
        states.append(hidden[torch.arange(len(part), device=device), last])
    return torch.cat(states).float()


def action_texts(env, actions, vocab, with_consequences) -> dict:
    """Tokens that are appended to the history for each action."""
    texts = {}
    for action in actions:
        texts[action] = vocab.encode(env.action_text(action))
        if with_consequences:
            texts[action] = texts[action] + vocab.encode(env.clone().step(action))
    return texts


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def head_dataset(data_cfg, vocab, args) -> FSADataset:
    """Training problems. The energy head reads one position per item together
    with its counterfactual actions; the value head samples its own states."""
    candidates = {} if args.head == "value" else dict(
        anchors_per_problem=19, anchors_necessary_only=True, geo_rank_k=8,
        invalid_counterfactual_k=4, invalid_counterfactual_unresolved_only=True,
        invalid_counterfactual_resolved_k=2, distractor_prob=0.35,
        max_distractors=8)
    return FSADataset(
        vocab, size=args.train_size, seed=args.seed + 1,
        depth_range=tuple(data_cfg.depth_range),
        branching_factor=data_cfg.branching_factor,
        side_facts_per_step=data_cfg.side_facts_per_step, **candidates)


def energy_loss(head, encode, item, invalid_text, with_consequences):
    """Ranks the necessary action below every counterfactual one; feasible and
    infeasible counterfactuals have equal weight. ``None`` without candidates."""
    if not item.get("ga_alt_actions"):
        return None
    t = item["ga_t"]
    prompt = [x for sentence in item["prompt"] for x in sentence]
    history = list(prompt)
    for action, step in zip(item["actions"][:t], item["steps"][:t]):
        history += list(action) + list(step)
    actions = [item["actions"][t], *item["ga_alt_actions"]]
    consequences = [item["steps"][t], *item["ga_alt_steps"]]
    candidates = [
        history + list(a) + (list(c) if with_consequences else [])
        for a, c in zip(actions, consequences)
    ]
    initial, root, *states = encode([prompt, history, *candidates])
    states = torch.stack(states)
    energy = head(root.expand_as(states), states, initial.expand_as(states))
    infeasible = torch.tensor(
        [list(c) == invalid_text for c in consequences[1:]], device=energy.device)
    terms = [
        F.softplus(energy[0] - energy[1:][mask]).mean()
        for mask in (~infeasible, infeasible) if mask.any()
    ]
    return sum(terms) / len(terms)


def sample_states(problem, vocab, rng, args):
    """Histories of a random feasible trajectory and of up to ``--rollout``
    further actions from its last state, with the remaining necessary steps."""
    def encode_step(env, action):
        text = vocab.encode(env.action_text(action))
        return text + vocab.encode(env.step(action))

    env = problem.make_env()
    prompt = [t for s in problem.prompt_sentences for t in vocab.encode(s)]
    history = list(prompt)
    length = rng.randrange(0, max(1, 4 * len(problem.necessary) // 2))
    for _ in range(length):
        if env.solved:
            break
        menu = list(env.feasible_actions())
        necessary = [a for a in menu if a in problem.necessary]
        if necessary and rng.random() < args.necessary_prob:
            action = rng.choice(necessary)
        else:
            action = rng.choice(menu)
        history = history + encode_step(env, action)
    samples = [(history, env.remaining_necessary())]
    menu = list(env.feasible_actions())
    if env.solved or not menu:
        return prompt, samples

    texts = action_texts(env, menu, vocab, args.with_consequences)
    rng.shuffle(menu)
    necessary = [a for a in menu if a in problem.necessary]
    other = [a for a in menu if a not in problem.necessary]
    sequence = []
    for _ in menu[:args.rollout]:
        if necessary and rng.random() < args.necessary_prob:
            sequence.append(necessary.pop(0))
        elif other:
            sequence.append(other.pop(0))
        elif necessary:
            sequence.append(necessary.pop(0))
    env = env.clone()
    for action in sequence:
        env.step(action)
        history = history + texts[action]
        samples.append((history, env.remaining_necessary()))
    return prompt, samples


def value_loss(head, encode, problem, vocab, rng, args):
    prompt, samples = sample_states(problem, vocab, rng, args)
    initial, *states = encode([prompt, *(tokens for tokens, _ in samples)])
    states = torch.stack(states)
    target = torch.tensor([float(y) for _, y in samples], device=states.device)
    value = head(states, states, initial.expand_as(states))
    return F.smooth_l1_loss(value, target) / args.batch_size


def train(args) -> None:
    seed_everything(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model, vocab, data_cfg, lm_args = load_lm(args.lm, args.device)
    if data_cfg.name != "fsa":
        raise ValueError("the heads are implemented for the FSA task")
    model.requires_grad_(False)
    head = HEADS[args.head](lm_args["d_model"]).to(args.device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    data = head_dataset(data_cfg, vocab, args)
    invalid_text = vocab.encode(data.INVALID_OUTCOME)
    rng = random.Random(args.seed)
    order = list(range(len(data)))
    if args.head == "energy":
        rng.shuffle(order)
    order = iter(order)

    def encode(sequences):
        return last_states(
            model, sequences, vocab.pad_id, args.device, lm_args["max_len"])

    def next_loss():
        if args.head == "value":
            problem, _ = data.problem(rng.randrange(len(data)))
            return value_loss(head, encode, problem, vocab, rng, args)
        loss = None
        while loss is None:
            loss = energy_loss(head, encode, data[next(order)], invalid_text,
                               args.with_consequences)
        return loss

    with open(out / "metrics.jsonl", "w") as log:
        for step in range(1, args.max_steps + 1):
            total = 0.0
            for _ in range(args.batch_size):
                loss = next_loss()
                loss.backward()
                total += loss.item()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if step % args.log_every == 0 or step == args.max_steps:
                record = {"step": step, "loss": total}
                print(json.dumps(record), file=log, flush=True)
                print(json.dumps(record), flush=True)
    torch.save({"model": head.state_dict(), "args": vars(args)}, out / "head.pt")


# --------------------------------------------------------------------------
# Planning
# --------------------------------------------------------------------------
class FrozenLMPolicy:
    """Beam search over the actions that are feasible in the current state.

    The energy of a sequence is the mean of the energies of its prefixes. Every
    first action is expanded, up to ``max_expand`` sequences are extended at
    every further depth, and each keeps its ``branch`` best continuations.
    """

    def __init__(self, model, head, vocab, device, max_len, with_consequences,
                 depth=1, branch=4, max_expand=64, cap_mult=4.0):
        self.model, self.head, self.vocab = model, head, vocab
        self.device, self.max_len = device, max_len
        self.with_consequences = with_consequences
        self.depth, self.branch, self.max_expand = depth, branch, max_expand
        self.cap_mult = cap_mult
        self.counter = ComputeCounter()

    def _states(self, sequences):
        return last_states(self.model, sequences, self.vocab.pad_id, self.device,
                           self.max_len, counter=self.counter)

    def select(self, env, prompt, history):
        menu = list(env.feasible_actions())
        texts = action_texts(env, menu, self.vocab, self.with_consequences)
        initial, root = self._states([prompt, history])

        def energies(sequences):
            states = self._states([
                history + [t for a in sequence if a is not None for t in texts[a]]
                for sequence in sequences
            ])
            self.counter.energy_forwards += len(sequences)
            return self.head(root.expand_as(states), states,
                             initial.expand_as(states)).float().tolist()

        def mean(item):
            return sum(item[1]) / len(item[1])

        # A beam is a pair (sequence, energies of its prefixes).
        first = [(a,) for a in menu]
        beams = [(s, [e]) for s, e in zip(first, energies(first))]
        for _ in range(1, self.depth):
            beams = sorted(beams, key=mean)[:self.max_expand]
            extensions = [
                [sequence + (a,) for a in menu if a not in sequence]
                for sequence, _ in beams
            ]
            flat = [sequence for group in extensions for sequence in group]
            scores = iter(energies(flat) if flat else [])
            expanded = []
            for (sequence, prefix), group in zip(beams, extensions):
                if group:
                    children = [(s, prefix + [next(scores)]) for s in group]
                    expanded += sorted(children, key=mean)[:self.branch]
                else:
                    # Every action is used; the sequence stays as it is.
                    expanded.append((sequence + (None,), prefix + prefix[-1:]))
            beams = expanded
        return min(beams, key=mean)[0][0]

    def episode(self, problem, seed: int = 0) -> dict:
        self.counter.episodes += 1
        env = problem.make_env()
        prompt = [t for s in problem.prompt_sentences for t in self.vocab.encode(s)]
        history = list(prompt)
        limit = step_limit(problem, self.cap_mult)
        steps = distractors = 0
        while not env.solved and steps < limit and env.feasible_actions():
            action = self.select(env, prompt, history)
            distractors += int(action not in problem.necessary)
            history = history + self.vocab.encode(env.action_text(action))
            history = history + self.vocab.encode(env.step(action))
            steps += 1
        return episode_record(problem, env, steps, distractors)


def evaluate_checkpoint(args) -> None:
    seed_everything(args.seed)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    model, vocab, data_cfg, lm_args = load_lm(
        args.lm or ckpt["args"]["lm"], args.device)
    head = HEADS[ckpt["args"]["head"]](lm_args["d_model"]).to(args.device)
    head.load_state_dict(ckpt["model"])
    policy = FrozenLMPolicy(
        model, head.eval(), vocab, args.device, lm_args["max_len"],
        ckpt["args"]["with_consequences"], depth=args.depth, branch=args.branch,
        max_expand=args.beam_size, cap_mult=args.cap_mult)
    problems = build_problems(args, data_cfg, vocab)
    with torch.inference_mode():
        result = evaluate(policy.episode, problems, args)
    result["compute"] = policy.counter.report()
    write_result(result, args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    p = commands.add_parser("train")
    p.add_argument("--lm", required=True, help="checkpoint of lrjepa.baselines.token_lm")
    p.add_argument("--head", choices=tuple(HEADS), default="energy")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--with-consequences", action="store_true",
                   help="append the true consequence of every candidate action")
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--train-size", type=int, default=400_000)
    p.add_argument("--necessary-prob", type=float, default=0.5,
                   help="value head: probability of a necessary action")
    p.add_argument("--rollout", type=int, default=5,
                   help="value head: maximum number of imagined actions")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=device)

    p = commands.add_parser("eval")
    p.add_argument("--ckpt", required=True, help="head.pt of the train command")
    p.add_argument("--lm", help="language model, if it was moved after training")
    p.add_argument("--out", required=True, help="result file (JSON)")
    add_problem_arguments(p)
    p.add_argument("--depth", type=int, default=1, help="lookahead depth")
    p.add_argument("--branch", type=int, default=4)
    p.add_argument("--beam-size", type=int, default=64)
    p.add_argument("--cap-mult", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=device)

    args = parser.parse_args()
    (train if args.command == "train" else evaluate_checkpoint)(args)


if __name__ == "__main__":
    main()
