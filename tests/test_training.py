"""Every experiment configuration builds, trains one step and can be planned with."""

import random

import pytest
import torch
from conftest import EXPERIMENTS, SMALL, load_config

from lrjepa.data.stream import collate_stream
from lrjepa.planning.planner import Planner
from lrjepa.training.build import (
    build_dataset,
    build_model,
    build_objective,
    build_vocab,
    load_checkpoint,
)
from lrjepa.training.train import main as train


@pytest.mark.parametrize("name", EXPERIMENTS)
def test_gradients_are_finite(name):
    random.seed(0)
    cfg = load_config(f"experiment={name}", *SMALL)
    vocab = build_vocab(cfg.data)
    model = build_model(cfg, vocab)
    objective = build_objective(cfg, model)
    dataset = build_dataset(cfg, vocab, "train")
    batch = collate_stream([dataset[i] for i in range(2)], vocab.pad_id)
    loss = objective(model(batch), batch)
    loss = loss[0] if isinstance(loss, tuple) else loss
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert torch.isfinite(loss) and grads
    assert all(torch.isfinite(g).all() for g in grads)


@pytest.mark.parametrize("data", ["fsa", "igsm"])
def test_train_freeze_and_plan(data, tmp_path):
    common = [*SMALL, "train.batch_size=2", "train.microbatch_size=1",
              "train.num_workers=0", "train.max_steps=2", "train.eval_batches=1",
              "train.log_every=1"]
    train(load_config(f"experiment={data}_lrjepa", f"out_dir={tmp_path}/base", *common))
    train(load_config(f"experiment={data}_lrjepa_td", f"out_dir={tmp_path}/td",
                      f"init_from={tmp_path}/base/last.pt", "freeze_backbone=true",
                      *common))
    base = torch.load(tmp_path / "base/last.pt", weights_only=True)["model"]
    after = torch.load(tmp_path / "td/last.pt", weights_only=True)["model"]
    changed = {k for k in base if not torch.equal(base[k], after[k])}
    assert changed and all(k.startswith("horizon_energy_head.") for k in changed)

    model, vocab, cfg = load_checkpoint(tmp_path / "td/last.pt")
    problem = build_dataset(cfg, vocab, "val").base.problem(0)[0]
    for kw in (dict(scorer="goal_distance", search="icem", depth=1),
               dict(scorer="energy", search="icem", depth=2),
               dict(scorer="energy", search="beam", depth=2)):
        planner = Planner(model, vocab, torch.device("cpu"), cfg.model.max_len,
                          population=8, iterations=2, cap_mult=1.0, **kw)
        with torch.inference_mode():
            episode = planner.plan_episode(problem, seed=0)
        assert 0 < episode["steps"] <= episode["necessary"]
