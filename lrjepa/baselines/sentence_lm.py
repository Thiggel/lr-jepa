"""Sentence-level language model baseline.

The model encodes every sentence into one state, runs a causal transformer
over the sentence states and is trained to decode the next action of the
shortest solution. At evaluation it selects the feasible action with the
highest length-normalized log-likelihood.

    python -m lrjepa.baselines.sentence_lm train --data fsa --out runs/slm --max-steps 40000
    python -m lrjepa.baselines.sentence_lm eval --ckpt runs/slm/last.pt --out results/slm.json

``--looped`` replaces the transformer over sentence states with one shared
block that is applied several times.
"""

from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader, Dataset

from lrjepa.baselines.common import (
    add_training_arguments,
    autocast,
    fit,
    solution_dataset,
)
from lrjepa.data.problems import (
    add_problem_arguments,
    build_problems,
    load_data_config,
)
from lrjepa.models.sentence_lm import SentenceLM
from lrjepa.planning.episodes import episode_record, step_limit
from lrjepa.planning.evaluate import evaluate, write_result
from lrjepa.training.build import build_vocab, seed_everything

TRAIN_SEED = 1
MODEL_ARGUMENTS = ("d_model", "chunk_layers", "chunk_heads", "state_layers",
                   "state_heads", "dec_layers", "dec_heads", "max_chunk_len")


class SentenceStreams(Dataset):
    """Prompt sentences and the alternating actions and consequences of the
    shortest solution."""

    def __init__(self, data_cfg, vocab, size, seed, max_chunk_len):
        self.base = solution_dataset(data_cfg, vocab, size, seed)
        self.max_chunk_len = max_chunk_len

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        item, limit = self.base[index], self.max_chunk_len
        steps = [list(sentence[:limit])
                 for pair in zip(item["actions"], item["steps"])
                 for sentence in pair]
        return [list(s[:limit]) for s in item["prompt"]], steps


def pad_sentences(rows, pad_id: int, device="cpu"):
    """Lists of sentences -> tokens [B, C, L] and sentence mask [B, C]."""
    count = max(map(len, rows))
    length = max((len(s) for row in rows for s in row), default=1)
    tokens = torch.full((len(rows), count, length), pad_id, dtype=torch.long)
    mask = torch.zeros(len(rows), count, dtype=torch.bool)
    for b, row in enumerate(rows):
        for c, sentence in enumerate(row):
            tokens[b, c, : len(sentence)] = torch.tensor(sentence)
            mask[b, c] = True
    return tokens.to(device), mask.to(device)


def collate(items, pad_id: int) -> dict:
    prompt_tokens, prompt_mask = pad_sentences([p for p, _ in items], pad_id)
    step_tokens, step_mask = pad_sentences([s for _, s in items], pad_id)
    target_mask = step_mask.clone()
    target_mask[:, 1::2] = False  # consequences are observed, never predicted
    return {"prompt_tokens": prompt_tokens, "prompt_mask": prompt_mask,
            "step_tokens": step_tokens, "step_mask": step_mask,
            "target_mask": target_mask}


def build_model(args: dict, vocab) -> SentenceLM:
    return SentenceLM(
        len(vocab), vocab.pad_id, recurrent=args["looped"],
        train_loop_mean=args["loop_mean"], train_loop_max=args["loop_max"],
        eval_loops=args["eval_loops"],
        **{name: args[name] for name in MODEL_ARGUMENTS})


def train(args) -> None:
    seed_everything(args.seed)
    data_cfg = load_data_config(args.data)
    vocab = build_vocab(data_cfg)
    model = build_model(vars(args), vocab).to(args.device)
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")

    def loader(epoch):
        data = SentenceStreams(data_cfg, vocab, args.train_size,
                               TRAIN_SEED + epoch, args.max_chunk_len)
        return DataLoader(
            data, args.batch_size, shuffle=True, drop_last=True,
            num_workers=args.num_workers,
            collate_fn=lambda items: collate(items, vocab.pad_id))

    def loss_fn(batch):
        return model({k: v.to(args.device) for k, v in batch.items()}), {}

    fit(model, loader, loss_fn, args, {"args": vars(args)})


class SentenceLikelihoodPolicy:
    """Select the feasible action with the most likely text."""

    def __init__(self, model, vocab, device, max_chunk_len, cap_mult=4.0):
        self.model = model
        self.vocab = vocab
        self.device = device
        self.max_chunk_len = max_chunk_len
        self.cap_mult = cap_mult

    def encode(self, sentences):
        """Sentence states [1, C, D] and their mask."""
        ids = [self.vocab.encode(s)[: self.max_chunk_len] for s in sentences]
        tokens, mask = pad_sentences([ids], self.vocab.pad_id, self.device)
        return self.model.encode_chunks(tokens), mask

    def select(self, env, prompt, history):
        # The state model expects at least one step; an empty history is a
        # masked placeholder and the initial state is the context.
        steps, mask = self.encode(history or ["."])
        if not history:
            mask = torch.zeros_like(mask)
        initial, states = self.model.state_model(*prompt, steps, mask)
        context = states[:, -1] if history else initial
        actions = env.feasible_actions()
        ids = [self.vocab.encode(env.action_text(a))[: self.max_chunk_len]
               for a in actions]
        tokens = pad_sentences([ids], self.vocab.pad_id, self.device)[0][0]
        ce = self.model.decode_ce(context.expand(len(actions), -1), tokens)
        return actions[int(ce.argmin())]

    def episode(self, problem, seed: int = 0) -> dict:
        env = problem.make_env()
        prompt = self.encode(list(problem.prompt_sentences))
        history = []
        limit = step_limit(problem, self.cap_mult)
        steps = distractors = 0
        while not env.solved and steps < limit and env.feasible_actions():
            action = self.select(env, prompt, history)
            distractors += int(action not in problem.necessary)
            history.append(env.action_text(action))
            history.append(env.step(action))
            steps += 1
        return episode_record(problem, env, steps, distractors)


def evaluate_checkpoint(args) -> None:
    seed_everything(args.seed)
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    train_args = checkpoint["args"]
    data_cfg = load_data_config(train_args["data"])
    vocab = build_vocab(data_cfg)
    model = build_model(train_args, vocab)
    model.load_state_dict(checkpoint["model"])
    model.to(args.device).eval()
    if args.eval_loops is not None:
        model.state_model.encoder.eval_loops = args.eval_loops
    policy = SentenceLikelihoodPolicy(
        model, vocab, args.device, train_args["max_chunk_len"], args.cap_mult)
    problems = build_problems(args, data_cfg, vocab)
    with torch.inference_mode(), autocast(args.device):
        result = evaluate(policy.episode, problems, args)
    write_result(result, args)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("train")
    p.add_argument("--data", choices=("fsa", "igsm"), default="fsa")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--chunk-layers", type=int, default=2,
                   help="layers of the sentence encoder")
    p.add_argument("--chunk-heads", type=int, default=4)
    p.add_argument("--state-layers", type=int, default=4,
                   help="layers of the transformer over sentence states")
    p.add_argument("--state-heads", type=int, default=8)
    p.add_argument("--dec-layers", type=int, default=2)
    p.add_argument("--dec-heads", type=int, default=4)
    p.add_argument("--max-chunk-len", type=int, default=64,
                   help="tokens per sentence")
    p.add_argument("--looped", action="store_true")
    p.add_argument("--loop-mean", type=float, default=4.0,
                   help="mean number of iterations in training")
    p.add_argument("--loop-max", type=int, default=8)
    p.add_argument("--eval-loops", type=int, default=4)
    add_training_arguments(p, lr=3e-4, batch_size=16)

    p = commands.add_parser("eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True, help="result file (JSON)")
    add_problem_arguments(p)
    p.add_argument("--eval-loops", type=int,
                   help="looped model: number of iterations")
    p.add_argument("--cap-mult", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device",
                   default="cuda" if torch.cuda.is_available() else "cpu")

    args = parser.parse_args()
    (train if args.command == "train" else evaluate_checkpoint)(args)


if __name__ == "__main__":
    main()
