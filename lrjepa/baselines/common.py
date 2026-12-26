"""Data, optimization loop and checkpoints shared by the baselines."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch

from lrjepa.data.fsa_env import FSADataset
from lrjepa.data.igsm_env import IGSMDataset

WARMUP_STEPS = 200


def solution_dataset(data_cfg, vocab, size: int, seed: int):
    """Problems with their shortest solution and no counterfactual actions."""
    if data_cfg.name == "fsa":
        return FSADataset(
            vocab, size=size, seed=seed,
            depth_range=tuple(data_cfg.depth_range),
            branching_factor=data_cfg.branching_factor,
            side_facts_per_step=data_cfg.side_facts_per_step,
            geo_rank_k=0, all_action_supervision=False)
    return IGSMDataset(
        vocab, size=size, seed=seed, modulus=data_cfg.modulus,
        n_vars_range=tuple(data_cfg.n_vars_range), leaf_prob=data_cfg.leaf_prob,
        steps_range=tuple(data_cfg.steps_range), distractor_prob=0.0,
        max_distractors=data_cfg.max_distractors, all_action_supervision=False)


def pad(sequences: list[list[int]], pad_id: int, device="cpu") -> torch.Tensor:
    """Right-padded [N, L] token tensor."""
    out = torch.full((len(sequences), max(map(len, sequences))), pad_id,
                     dtype=torch.long)
    for i, seq in enumerate(sequences):
        out[i, : len(seq)] = torch.tensor(seq)
    return out.to(device)


def autocast(device):
    kind = torch.device(device).type
    return torch.autocast(kind, dtype=torch.bfloat16, enabled=kind == "cuda")


def add_training_arguments(parser, *, lr: float, batch_size: int) -> None:
    group = parser.add_argument_group("optimization")
    group.add_argument("--out", required=True, help="output directory")
    group.add_argument("--lr", type=float, default=lr)
    group.add_argument("--weight-decay", type=float, default=0.05)
    group.add_argument("--batch-size", type=int, default=batch_size)
    group.add_argument("--max-steps", type=int, help="number of updates")
    group.add_argument("--max-seconds", type=float,
                       help="stop after this wall-clock time")
    group.add_argument("--train-size", type=int, default=500_000,
                       help="number of generated problems per epoch")
    group.add_argument("--num-workers", type=int, default=8)
    group.add_argument("--log-every", type=int, default=100)
    group.add_argument("--seed", type=int, default=0)
    group.add_argument("--device",
                       default="cuda" if torch.cuda.is_available() else "cpu")


def fit(model, make_loader, loss_fn, args, checkpoint: dict,
        decay_steps: int | None = None) -> None:
    """Minimize ``loss_fn(batch) -> (loss, metrics)`` with AdamW.

    ``make_loader(epoch)`` returns the batches of an epoch. Training stops
    after ``--max-steps`` updates or ``--max-seconds`` seconds. ``last.pt`` is
    the final model, ``best.pt`` the one with the lowest running training loss.
    The learning rate is constant after the warm-up, or follows a cosine decay
    to a tenth of its value over ``decay_steps`` updates.
    """
    def factor(step):
        warmup = min(1.0, (step + 1) / WARMUP_STEPS)
        if decay_steps is None:
            return warmup
        progress = min(step / decay_steps, 1.0)
        return warmup * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))

    if args.max_steps is None and args.max_seconds is None:
        raise SystemExit("set --max-steps or --max-seconds")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95),
                                  weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    def save(name, step):
        torch.save({**checkpoint, "model": model.state_dict(), "step": step},
                   out / name)

    model.train()
    start, step, epoch, best, window, done = time.time(), 0, 0, float("inf"), [], False
    with open(out / "metrics.jsonl", "w") as log:
        while not done:
            for batch in make_loader(epoch):
                with autocast(args.device):
                    loss, metrics = loss_fn(batch)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
                optimizer.step()
                schedule.step()
                step += 1
                window.append(loss.item())
                seconds = time.time() - start
                done = ((args.max_steps is not None and step >= args.max_steps)
                        or (args.max_seconds is not None
                            and seconds >= args.max_seconds))
                if step % args.log_every == 0 or done:
                    mean = sum(window) / len(window)
                    window = []
                    row = {"step": step, "seconds": round(seconds, 1),
                           "loss": mean, **metrics}
                    log.write(json.dumps(row) + "\n")
                    log.flush()
                    print(json.dumps(row), flush=True)
                    if mean < best:
                        best = mean
                        save("best.pt", step)
                    save("last.pt", step)
                if done:
                    break
            epoch += 1
