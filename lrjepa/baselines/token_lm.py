"""Token-level language model baselines.

The model reads the premises and the question and is trained by next-token
cross-entropy on the actions of the shortest solution and their consequences.
At evaluation it selects among the feasible actions by the length-normalized
log-likelihood of their text, optionally after a lookahead search over the
continuations.

    python -m lrjepa.baselines.token_lm train --data fsa --out runs/lm --max-steps 40000
    python -m lrjepa.baselines.token_lm eval --ckpt runs/lm/best.pt --out results/lm.json

Variants (option ``--model``): ``transformer``; ``looped``, one shared block
applied several times; ``looped_injected``, a shared block that receives the
input embedding again in every iteration (Geiping et al., 2025).
``--counterfactuals`` (FSA) appends the counterfactual actions that the world
model is trained on to the solution, written as text.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from lrjepa.baselines.common import (
    add_training_arguments,
    autocast,
    fit,
    pad,
    solution_dataset,
)
from lrjepa.data.fsa_env import FSADataset
from lrjepa.data.problems import (
    add_problem_arguments,
    build_problems,
    load_data_config,
)
from lrjepa.models.language_model import DecoderLM, InjectedLoopedEncoder
from lrjepa.planning.compute import ComputeCounter
from lrjepa.planning.episodes import episode_record, step_limit
from lrjepa.planning.evaluate import evaluate, write_result
from lrjepa.training.build import build_vocab, seed_everything

TRAIN_SEED = 1


# --------------------------------------------------------------------- data


def counterfactual_dataset(data_cfg, vocab, size: int, seed: int) -> FSADataset:
    """Every item is one position of a solution with its counterfactuals:
    2 feasible, up to 16 infeasible and 8 redundant actions, with rollouts."""
    return FSADataset(
        vocab, size=size, seed=seed, depth_range=tuple(data_cfg.depth_range),
        branching_factor=data_cfg.branching_factor,
        side_facts_per_step=data_cfg.side_facts_per_step,
        anchors_per_problem=19, depth_uniform_anchors=False,
        geo_rank_k=2, geo_rank_horizons=[1, 2, 4, 8], geo_rank_horizon=8,
        geo_rank_rollout_for_h1=True, geo_rank_rollouts=2,
        invalid_counterfactual_k=16, invalid_counterfactual_unresolved_only=True,
        invalid_counterfactual_resolved_k=8, rollout_counterfactual_k=8,
        all_action_supervision=True)


class TokenStreams(Dataset):
    """Prompt and solution as one token sequence, with the loss mask.

    With ``counterfactuals`` the solution is followed by branches
    ``; c<t> <action> <consequence> [<action> <consequence> ...]``, where
    ``c<t>`` names the step at which the branch leaves the solution. The first
    branch is the solution action itself. Branches that exceed ``max_len`` are
    dropped.
    """

    def __init__(self, data_cfg, vocab, size, seed, max_len, counterfactuals=False):
        build = counterfactual_dataset if counterfactuals else solution_dataset
        self.base = build(data_cfg, vocab, size, seed)
        self.vocab = vocab
        self.max_len = max_len
        self.counterfactuals = counterfactuals

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item = self.base[index]
        tokens = [t for sentence in item["prompt"] for t in sentence]
        n_prompt = len(tokens)
        for action, outcome in zip(item["actions"], item["steps"]):
            tokens += [*action, *outcome]
        tokens = tokens[: self.max_len]
        if self.counterfactuals:
            for branch in self.branches(item):
                if len(tokens) + len(branch) > self.max_len:
                    break
                tokens += branch
        return tokens, min(n_prompt, len(tokens))

    def branches(self, item) -> list[list[int]]:
        if "ga_t" not in item:
            return []
        t = int(item["ga_t"])
        head = self.vocab.encode(f"; c{t}")
        candidates = [(item["actions"][t], item["steps"][t]),
                      *zip(item["ga_alt_actions"], item["ga_alt_steps"])]
        out = []
        for c, (action, outcome) in enumerate(candidates):
            continuations = []
            if item.get("ga_rollout_actions") is not None:
                for actions, outcomes in zip(item["ga_rollout_actions"][c],
                                             item["ga_rollout_steps"][c]):
                    # The first action is the candidate, and the outcomes
                    # start with those of the solution prefix.
                    tail = [tok for a, o in zip(actions[1:], outcomes[t + 1:])
                            for tok in (*a, *o)]
                    if tail not in continuations:
                        continuations.append(tail)
            for tail in continuations or [[]]:
                out.append([*head, *action, *outcome, *tail])
        return out


def collate(items, pad_id):
    tokens = pad([t for t, _ in items], pad_id)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    for i, (seq, n_prompt) in enumerate(items):
        mask[i, n_prompt: len(seq)] = True
    return tokens, mask


# -------------------------------------------------------------------- model


def build_model(args: dict, vocab) -> DecoderLM:
    looped = args["model"] != "transformer"
    kwargs = {}
    if looped:
        kwargs = dict(train_loop_mean=args["loop_mean"],
                      train_loop_max=args["loop_max"],
                      eval_loops=args["eval_loops"])
    model = DecoderLM(
        len(vocab), vocab.pad_id, d_model=args["d_model"],
        n_layers=args["n_layers"], n_heads=args["n_heads"],
        max_len=args["max_len"], recurrent=looped,
        pos_kind=args.get("pos_kind", "rope"), **kwargs)
    if args["model"] == "looped_injected":
        model.blocks = InjectedLoopedEncoder(
            args["d_model"], args["n_heads"], loop_mean=args["loop_mean"],
            loop_max=args["loop_max"], eval_loops=args["eval_loops"])
    return model


def load_lm(path, device):
    """Return ``(model.eval(), vocab, data_cfg, training arguments)``."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    args = state["args"]
    data_cfg = load_data_config(args["data"])
    vocab = build_vocab(data_cfg)
    model = build_model(args, vocab)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), vocab, data_cfg, args


def train(args) -> None:
    if args.counterfactuals and args.data != "fsa":
        raise SystemExit("--counterfactuals is implemented for --data fsa")
    seed_everything(args.seed)
    data_cfg = load_data_config(args.data)
    vocab = build_vocab(data_cfg)
    model = build_model(vars(args), vocab).to(args.device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    def loader(epoch):
        data = TokenStreams(data_cfg, vocab, args.train_size, TRAIN_SEED + epoch,
                            args.max_len, args.counterfactuals)
        return DataLoader(
            data, args.batch_size, shuffle=True, drop_last=True,
            num_workers=args.num_workers,
            collate_fn=lambda items: collate(items, vocab.pad_id))

    def loss_fn(batch):
        tokens, mask = (x.to(args.device) for x in batch)
        logits = model(tokens)
        ce = F.cross_entropy(logits[:, :-1].flatten(0, 1).float(),
                             tokens[:, 1:].flatten(), reduction="none")
        target = mask[:, 1:].flatten().float()
        return (ce * target).sum() / target.sum().clamp(min=1), {}

    fit(model, loader, loss_fn, args, {"args": vars(args)})


# ------------------------------------------------------------------- policy


@dataclass
class Path:
    """A partial plan of the lookahead search."""

    first: object
    context: list
    env: object
    scores: list = field(default_factory=list)

    @property
    def value(self) -> float:
        return sum(self.scores) / len(self.scores)


class LikelihoodPolicy:
    """Select the feasible action with the most likely text.

    With ``depth`` > 1, a search over action sequences appends every action and
    its consequence to the context: at each level the ``max_expand`` best paths
    are extended by all feasible actions, the ``branch`` most likely ones are
    kept per path, and the first action of the path with the highest mean
    score is executed.
    """

    def __init__(self, model, vocab, device, max_len, depth=1, branch=4,
                 max_expand=64, score_batch=64, cap_mult=4.0):
        self.model = model
        self.vocab = vocab
        self.device = device
        self.max_len = max_len
        self.depth = depth
        self.branch = branch
        self.max_expand = max_expand
        self.score_batch = score_batch
        self.cap_mult = cap_mult
        self.counter = ComputeCounter()

    def score(self, nodes) -> list[list[float]]:
        """Mean token log-likelihood of the candidates of every
        ``(context, candidates)`` pair."""
        sequences, starts = [], []
        for context, candidates in nodes:
            room = self.max_len - max(map(len, candidates), default=0)
            context = context[-room:]
            for candidate in candidates:
                sequences.append(context + candidate)
                starts.append(len(context))
        scores = []
        for i in range(0, len(sequences), self.score_batch):
            chunk, start = (x[i:i + self.score_batch] for x in (sequences, starts))
            tokens = pad(chunk, self.vocab.pad_id, self.device)
            start = torch.tensor(start, device=self.device)
            length = torch.tensor([len(s) for s in chunk], device=self.device) - start
            logp = self.model.sequence_logprob(tokens, start)
            scores += (logp / length).tolist()
            self.counter.backbone(*tokens.shape)
        out, k = [], 0
        for _, candidates in nodes:
            out.append(scores[k: k + len(candidates)])
            k += len(candidates)
        return out

    def expand(self, paths, keep) -> list[Path]:
        menus = []
        for path in paths:
            actions = [] if path.env.solved else path.env.feasible_actions()
            menus.append([(a, self.vocab.encode(path.env.action_text(a)))
                          for a in actions])
        scores = self.score([(p.context, [text for _, text in menu])
                             for p, menu in zip(paths, menus)])
        out = []
        for path, menu, values in zip(paths, menus, scores):
            if not menu:  # solved or without feasible action
                out.append(path)
                continue
            order = range(len(menu))
            if keep is not None:
                order = sorted(order, key=lambda j: -values[j])[:keep]
            for j in order:
                action, text = menu[j]
                env = path.env.clone()
                consequence = self.vocab.encode(env.step(action))
                out.append(Path(
                    action if path.first is None else path.first,
                    path.context + text + consequence, env,
                    path.scores + [values[j]]))
        return out

    def select(self, env, context):
        paths = self.expand([Path(None, context, env)], keep=None)
        for _ in range(1, self.depth):
            paths = sorted(paths, key=lambda p: -p.value)[: self.max_expand]
            paths = self.expand(paths, keep=self.branch)
        return max(paths, key=lambda p: p.value).first

    def episode(self, problem, seed: int = 0) -> dict:
        self.counter.episodes += 1
        env = problem.make_env()
        context = [t for s in problem.prompt_sentences for t in self.vocab.encode(s)]
        limit = step_limit(problem, self.cap_mult)
        steps = distractors = 0
        while not env.solved and steps < limit and env.feasible_actions():
            action = self.select(env, context)
            distractors += int(action not in problem.necessary)
            context = context + self.vocab.encode(env.action_text(action))
            context = context + self.vocab.encode(env.step(action))
            steps += 1
        return episode_record(problem, env, steps, distractors)


def evaluate_checkpoint(args) -> None:
    seed_everything(args.seed)
    model, vocab, data_cfg, train_args = load_lm(args.ckpt, args.device)
    if args.eval_loops is not None:
        model.blocks.eval_loops = args.eval_loops
    policy = LikelihoodPolicy(
        model, vocab, args.device, train_args["max_len"], depth=args.depth,
        branch=args.branch, max_expand=args.beam_size, cap_mult=args.cap_mult)
    problems = build_problems(args, data_cfg, vocab)
    with torch.inference_mode(), autocast(args.device):
        result = evaluate(policy.episode, problems, args)
    result["compute"] = policy.counter.report()
    write_result(result, args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train")
    p.add_argument("--data", choices=("fsa", "igsm"), default="fsa")
    p.add_argument("--model", default="transformer",
                   choices=("transformer", "looped", "looped_injected"))
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--loop-mean", type=float, default=4.0,
                   help="looped models: mean number of iterations in training")
    p.add_argument("--loop-max", type=int, default=8)
    p.add_argument("--eval-loops", type=int, default=4)
    p.add_argument("--counterfactuals", action="store_true")
    add_training_arguments(p, lr=3e-4, batch_size=16)

    p = commands.add_parser("eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True, help="result file (JSON)")
    add_problem_arguments(p)
    p.add_argument("--depth", type=int, default=1, help="lookahead depth")
    p.add_argument("--branch", type=int, default=4)
    p.add_argument("--beam-size", type=int, default=64)
    p.add_argument("--eval-loops", type=int,
                   help="looped models: number of iterations")
    p.add_argument("--cap-mult", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    (train if args.command == "train" else evaluate_checkpoint)(args)


if __name__ == "__main__":
    main()
