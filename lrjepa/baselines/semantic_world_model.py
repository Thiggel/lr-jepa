"""Semantic world model baseline (after Berg et al., 2025) on FSA.

A causal language model reads the history and a plan, i.e. the text of a
sequence of actions, and answers yes/no questions about the state after the
plan, such as whether a fact has been derived. Planning scores an action
sequence by the probability of "yes" to the question of whether the target has
been derived, so the model predicts the answer to the question instead of the
latent state.

    python -m lrjepa.baselines.semantic_world_model train --out runs/swm --max-steps 40000
    python -m lrjepa.baselines.semantic_world_model eval --ckpt runs/swm/last.pt \\
        --depth 4 --out results/swm_d4.json

The planner is the iCEM search of LR-JEPA with one difference in favor of this
baseline: the actions that may follow an action prefix are the ones that the
true environment allows after that prefix.
"""

from __future__ import annotations

import argparse
import random

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from lrjepa.baselines.common import (
    add_training_arguments,
    autocast,
    fit,
    pad,
)
from lrjepa.data.fsa import render_fact
from lrjepa.data.fsa_env import FSADataset
from lrjepa.data.problems import (
    add_problem_arguments,
    build_problems,
    load_data_config,
)
from lrjepa.data.vocab import Vocab
from lrjepa.planning.evaluate import evaluate, write_result
from lrjepa.planning.planner import Planner
from lrjepa.training.build import build_vocab, seed_everything

PLAN, QUESTION, ANSWER, YES, NO = "<plan>", "<q>", "<a>", "<yes>", "<no>"
TRAIN_SEED = 1
DETOUR_PROB = 0.15       # detours in the executed history
SUFFIX_TOKENS = 160      # room for the plan and the question after the history


def semantic_vocab(data_cfg) -> Vocab:
    """The vocabulary of the task followed by the five marker tokens."""
    words = list(build_vocab(data_cfg).token_to_id)[2:]  # without <pad>, <unk>
    return Vocab(words + [PLAN, QUESTION, ANSWER, YES, NO])


# --------------------------------------------------------------------- data


class PlanQuestions(Dataset):
    """Every item holds ``plans_per_problem`` sequences for one problem,

        prompt, executed steps, <plan> actions (<q> fact <a> <yes>|<no>)*

    The first question asks for the target. The others ask for facts that the
    plan derives and for facts that are still missing after it.
    """

    def __init__(self, data_cfg, vocab: Vocab, size: int, seed: int,
                 plans_per_problem: int = 4, extra_questions: int = 4,
                 max_plan: int = 8, max_len: int = 4096):
        self.problems = FSADataset(
            build_vocab(data_cfg), size=size, seed=TRAIN_SEED,
            depth_range=tuple(data_cfg.depth_range),
            branching_factor=data_cfg.branching_factor,
            side_facts_per_step=data_cfg.side_facts_per_step)
        self.vocab = vocab
        self.size = size
        self.seed = seed
        self.plans_per_problem = plans_per_problem
        self.extra_questions = extra_questions
        self.max_plan = max_plan
        self.max_len = max_len

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, index: int):
        problem, _ = self.problems.problem(index)
        rng = random.Random(f"swm:{self.seed}:{index}")
        return [self.sample(problem, rng)
                for _ in range(self.plans_per_problem)]

    def sample(self, problem, rng):
        """(tokens, answer mask, mask of the executed steps)"""
        encode, ids = self.vocab.encode, self.vocab.token_to_id
        env = problem.make_env()
        tokens = [t for s in problem.prompt_sentences for t in encode(s)]
        prompt_len = len(tokens)

        def execute(action):
            tokens.extend(encode(env.action_text(action)))
            tokens.extend(encode(env.step(action)))

        # Half of the histories end at a uniform step of the solution, the
        # other half close enough to the end for a plan to reach the target.
        n = len(problem.expert_order)
        if rng.random() < 0.5:
            remaining = rng.randint(1, n)
        else:
            remaining = rng.randint(1, min(n, self.max_plan))
        for action in problem.expert_order[: n - remaining]:
            if rng.random() < DETOUR_PROB:
                detours = [a for a in env.feasible_actions()
                           if a not in problem.necessary]
                if detours:
                    execute(rng.choice(detours))
            if action in env.feasible_actions():
                execute(action)
        history_len = len(tokens)

        before = set(env.state)
        length = rng.randint(1, self.max_plan)
        p_necessary = rng.random() ** 0.5
        tokens.append(ids[PLAN])
        for _ in range(length):
            feasible = env.feasible_actions()
            if not feasible:
                break
            necessary = [a for a in feasible if a in problem.necessary]
            action = rng.choice(necessary) \
                if necessary and rng.random() < p_necessary \
                else rng.choice(feasible)
            env.step(action)
            tokens.extend(encode(env.action_text(action)))

        answers = []
        for fact, holds in self._questions(problem, before, env.state, rng):
            tokens += [ids[QUESTION], *encode(render_fact(fact)), ids[ANSWER]]
            answers.append(len(tokens))
            tokens.append(ids[YES if holds else NO])
        answer_mask = [False] * len(tokens)
        for position in answers:
            answer_mask[position] = True
        step_mask = [prompt_len <= i < history_len for i in range(len(tokens))]
        return (tokens[-self.max_len:], answer_mask[-self.max_len:],
                step_mask[-self.max_len:])

    def _questions(self, problem, before, after, rng):
        target = problem.p.target
        conclusions = {problem.p.rules[a].conclusion
                       for a in problem.action_order}
        derived = sorted((f for f in after if f not in before and f != target),
                         key=str)
        missing = sorted((f for f in conclusions
                          if f not in after and f != target), key=str)
        rng.shuffle(derived)
        rng.shuffle(missing)
        half = self.extra_questions // 2
        extra = [(f, True) for f in derived[:half]]
        extra += [(f, False) for f in missing[:half]]
        rng.shuffle(extra)
        return [(target, target in after)] + extra


def collate(items, pad_id: int):
    sequences = [s for item in items for s in item]
    tokens, answers, steps = zip(*sequences)
    return (pad(tokens, pad_id), pad(answers, 0).bool(), pad(steps, 0).bool())


# -------------------------------------------------------------------- model


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_mult: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model), nn.GELU(),
            nn.Linear(ff_mult * d_model, d_model))

    def forward(self, x, past=None, mask=None):
        b, n, d = x.shape
        q, k, v = (t.view(b, n, self.n_heads, -1).transpose(1, 2)
                   for t in self.qkv(self.ln1(x)).split(d, dim=-1))
        if past is not None:
            k, v = (torch.cat([p.expand(b, -1, -1, -1), t], dim=2)
                    for p, t in zip(past, (k, v)))
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None)
        x = x + self.proj(out.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.ln2(x)), (k, v)


class SemanticWorldModel(nn.Module):
    """Causal transformer with learned positions and a key/value cache."""

    def __init__(self, vocab_size: int, pad_id: int, d_model: int = 256,
                 n_layers: int = 6, n_heads: int = 8, max_len: int = 4096):
        super().__init__()
        self.max_len = max_len
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.02)
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads) for _ in range(n_layers))
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, tokens, cache=None):
        """Logits [B, L, V] and the cache.

        ``cache`` belongs to one prefix, which all B sequences continue.
        """
        n = tokens.shape[1]
        start = 0 if cache is None else cache[0][0].shape[2]
        x = self.tok(tokens) + self.pos[:, start: start + n]
        mask = None
        if cache is not None:
            mask = torch.ones(n, start + n, dtype=torch.bool,
                              device=tokens.device).tril(start)
        new_cache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if cache is None else cache[i], mask)
            new_cache.append(kv)
        return self.head(self.norm(x)), new_cache


# ----------------------------------------------------------------- planning


class SemanticPlanner(Planner):
    """The planner of LR-JEPA with -log p(yes) of the target question as the
    score of an action sequence. States are token histories."""

    def __init__(self, model, vocab, device, max_len, **kwargs):
        super().__init__(model, vocab, device, max_len, scorer="energy",
                         search="icem", **kwargs)
        self._cached, self._cache = None, None

    def _encode(self, histories):
        return histories

    def _encode_actions(self, history, phrases):
        return phrases

    def _continuations(self, sequence, pool, ctx):
        env = ctx["env"].clone()
        for action in sequence:
            if action in env.feasible_actions():
                env.step(action)
        if env.solved:
            return []
        return [a for a in env.feasible_actions() if a not in sequence]

    def _prefix(self, history):
        """Key/value cache of the history, shared by all plans of a step."""
        if history is not self._cached:
            context = history[-(self.max_len - SUFFIX_TOKENS):]
            tokens = torch.tensor([context], device=self.device)
            _, self._cache = self.model(tokens)
            self._cached = history
            self.counter.backbone(1, len(context))
        return self._cache

    def _score_chunk(self, sequences, ctx):
        ids = self.vocab.token_to_id
        target = self.vocab.encode(render_fact(ctx["env"].fp.p.target))
        suffixes = [
            [ids[PLAN]]
            + [t for a in sequence if a is not None for t in ctx["codes"][a]]
            + [ids[QUESTION], *target, ids[ANSWER]]
            for sequence in sequences]
        cache = self._prefix(ctx["state"])
        tokens = pad(suffixes, self.vocab.pad_id, self.device)
        logits, _ = self.model(tokens, cache)
        self.counter.backbone(*tokens.shape)
        last = torch.tensor([len(s) - 1 for s in suffixes], device=self.device)
        logits = logits[torch.arange(len(suffixes), device=self.device), last]
        answers = logits.float()[:, [ids[YES], ids[NO]]]
        return -F.log_softmax(answers, dim=-1)[:, 0]


# ----------------------------------------------------------------- commands


def train(args) -> None:
    seed_everything(args.seed)
    data_cfg = load_data_config("fsa")
    vocab = semantic_vocab(data_cfg)
    data = PlanQuestions(data_cfg, vocab, args.train_size, args.seed,
                         max_len=args.max_len)
    model = SemanticWorldModel(
        len(vocab), vocab.pad_id, args.d_model, args.n_layers, args.n_heads,
        args.max_len).to(args.device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    yes, no = vocab.token_to_id[YES], vocab.token_to_id[NO]

    def loader(epoch):
        return DataLoader(
            data, args.batch_size, shuffle=True, drop_last=True,
            num_workers=args.num_workers,
            collate_fn=lambda items: collate(items, vocab.pad_id))

    def loss_fn(batch):
        tokens, answers, steps = (t.to(args.device) for t in batch)
        logits = model(tokens)[0][:, :-1].float()
        targets, answers, steps = tokens[:, 1:], answers[:, 1:], steps[:, 1:]
        ce = F.cross_entropy(logits.transpose(1, 2), targets, reduction="none")
        answer_loss = ce[answers].mean()
        text_loss = (ce * steps).sum() / steps.sum().clamp(min=1)
        correct = (logits[..., yes] > logits[..., no]) == (targets == yes)
        return answer_loss + args.text_weight * text_loss, {
            "answer_loss": answer_loss.item(), "text_loss": text_loss.item(),
            "answer_accuracy": correct[answers].float().mean().item()}

    fit(model, loader, loss_fn, args, {"args": vars(args)},
        decay_steps=args.train_size // args.batch_size)


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    a = ckpt["args"]
    data_cfg = load_data_config("fsa")
    vocab = semantic_vocab(data_cfg)
    model = SemanticWorldModel(len(vocab), vocab.pad_id, a["d_model"],
                               a["n_layers"], a["n_heads"], a["max_len"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), vocab, data_cfg


def evaluate_checkpoint(args) -> None:
    seed_everything(args.seed)
    model, vocab, data_cfg = load_model(args.ckpt, args.device)
    planner = SemanticPlanner(
        model, vocab, args.device, model.max_len, depth=args.depth,
        population=args.population, iterations=args.iterations,
        cap_mult=args.cap_mult)
    problems = build_problems(args, data_cfg, vocab)
    with torch.inference_mode(), autocast(args.device):
        result = evaluate(planner.plan_episode, problems, args)
    result["compute"] = planner.counter.report()
    write_result(result, args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=6)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--text-weight", type=float, default=1.0,
                   help="weight of the next-token loss on the executed steps")
    add_training_arguments(p, lr=3e-4, batch_size=4)
    p.set_defaults(train_size=200_000)

    p = commands.add_parser("eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True, help="result file (JSON)")
    add_problem_arguments(p)
    p.add_argument("--depth", type=int, default=1, help="planning depth")
    p.add_argument("--population", type=int, default=128)
    p.add_argument("--iterations", type=int, default=3)
    p.add_argument("--cap-mult", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    (train if args.command == "train" else evaluate_checkpoint)(args)


if __name__ == "__main__":
    main()
