"""Train an LR-JEPA world model.

    python -m lrjepa.training.train experiment=fsa_lrjepa seed=0
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import hydra
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from lrjepa.data.stream import FreshEpochSampler, collate_stream
from lrjepa.training.build import (
    build_dataset,
    build_model,
    build_objective,
    build_vocab,
    seed_everything,
)
from lrjepa.training.optim import cosine_warmup, ema_momentum, parameter_groups


class CSVLogger:
    """Append rows to a CSV file; rewrite it when a new column appears."""

    def __init__(self, path: Path):
        self.path, self.rows, self.fields = path, [], []

    def log(self, **row) -> None:
        self.rows.append(row)
        new = [k for k in row if k not in self.fields]
        self.fields += new
        with open(self.path, "w" if new else "a", newline="") as f:
            writer = csv.DictWriter(f, self.fields)
            if new:
                writer.writeheader()
            writer.writerows(self.rows if new else [row])


def to_device(batch, device):
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in batch.items()}


@torch.no_grad()
def validate(model, objective, loader, n_batches, device, autocast, pad_id):
    model.eval()
    sums, n = {}, 0
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        batch = to_device(batch, device)
        batch["pad_id"] = pad_id
        with autocast():
            total, items = objective(model(batch), batch)
        for k, v in {**items, "total": float(total)}.items():
            sums[k] = sums.get(k, 0.0) + v
        n += 1
    model.train()
    return {k: v / max(n, 1) for k, v in sums.items()}


@hydra.main(config_path="../../configs", config_name="train", version_base=None)
def main(cfg) -> None:
    torch.multiprocessing.set_sharing_strategy("file_system")
    t = cfg.train
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, out_dir / "config.yaml", resolve=True)
    seed_everything(cfg.seed)
    device = torch.device(cfg.device)
    cuda = device.type == "cuda"

    vocab = build_vocab(cfg.data)
    model = build_model(cfg, vocab).to(device)
    if cfg.init_from:
        state = torch.load(cfg.init_from, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
    if cfg.freeze_backbone:
        for name, p in model.named_parameters():
            p.requires_grad_(name.startswith("horizon_energy_head."))
    objective = build_objective(cfg, model).to(device)
    if t.batch_size % t.microbatch_size:
        raise ValueError("microbatch_size must divide batch_size")
    if t.microbatch_size % cfg.data.group_anchors:
        raise ValueError("group_anchors must divide microbatch_size")
    accum = t.batch_size // t.microbatch_size

    train_set = build_dataset(cfg, vocab, "train")
    val_set = build_dataset(cfg, vocab, "val")
    sampler = FreshEpochSampler(train_set, seed=cfg.seed, group=cfg.data.group_anchors)

    def loader(dataset, workers, **kw):
        if workers:
            kw.update(persistent_workers=True, prefetch_factor=4)
        return DataLoader(
            dataset, batch_size=t.microbatch_size, num_workers=workers,
            collate_fn=lambda b: collate_stream(b, vocab.pad_id), **kw)

    train_loader = loader(train_set, t.num_workers, sampler=sampler, drop_last=True)
    val_loader = loader(val_set, min(t.num_workers, 4))

    total = t.epochs * (len(train_loader) // accum)
    if t.max_steps is not None:
        total = min(total, t.max_steps)
    opt = torch.optim.AdamW(
        parameter_groups(model, t.lr, t.encoder_lr_mult, t.weight_decay),
        betas=tuple(t.betas), fused=cuda)

    # The inference fast path of nn.TransformerEncoderLayer ignores CPU autocast and
    # fails on mixed dtypes during validation, so it stays off.
    torch.backends.mha.set_fastpath_enabled(False)

    def autocast():
        return torch.autocast(device.type, torch.bfloat16, enabled=t.precision == "bf16")

    log = CSVLogger(out_dir / "metrics.csv")
    step, start, best = 0, time.time(), float("inf")

    def save(name, val=None):
        tmp = out_dir / f"{name}.tmp"
        torch.save(dict(model=model.state_dict(), step=step, val=val,
                        cfg=OmegaConf.to_container(cfg, resolve=True)), tmp)
        tmp.replace(out_dir / f"{name}.pt")

    def finished():
        return step >= total or (
            t.max_seconds is not None and time.time() - start >= t.max_seconds)

    model.train()
    epoch, sums = 0, {}
    while not finished():
        sampler.set_epoch(epoch)
        for i, batch in enumerate(train_loader):
            batch = to_device(batch, device)
            batch["pad_id"] = vocab.pad_id
            with autocast():
                out = model(batch)
                loss, items = objective(out, batch)
            (loss / accum).backward()
            for k, v in {**items, "total": loss.item()}.items():
                sums[k] = sums.get(k, 0.0) + v / accum
            if (i + 1) % accum:
                continue
            factor = cosine_warmup(step, total, t.warmup_steps, t.lr_floor)
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * factor
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.update_teachers(ema_momentum(step, total, t.ema_start, t.ema_end))
            if step % t.log_every == 0:
                row = dict(split="train", step=step, **sums, grad_norm=float(norm),
                           lr=t.lr * factor, seconds=round(time.time() - start, 1))
                log.log(**row)
                print(f"step {step}/{total} loss {row['total']:.4f} "
                      f"grad {row['grad_norm']:.2f} {row['seconds']:.0f}s", flush=True)
            step, sums = step + 1, {}
            if step % t.checkpoint_every_steps == 0:
                save("last")
            if finished():
                break
        opt.zero_grad(set_to_none=True)
        sums = {}
        val = validate(model, objective, val_loader, t.eval_batches, device,
                       autocast, vocab.pad_id)
        log.log(split="val", step=step, **val)
        save("last", val)
        if val["total"] < best:
            best = val["total"]
            save("best", val)
        epoch += 1
    (out_dir / "training_complete.json").write_text(json.dumps(
        dict(steps=step, best_val_total=best, seconds=time.time() - start), indent=2))


if __name__ == "__main__":
    main()
