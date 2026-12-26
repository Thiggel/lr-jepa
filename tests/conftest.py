from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir

from lrjepa.data.problems import load_data_config
from lrjepa.training.build import build_vocab

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
EXPERIMENTS = sorted(p.stem for p in (CONFIGS / "experiment").glob("*.yaml"))
SMALL = [
    "device=cpu", "data.group_anchors=1", "model.d_model=32", "model.n_layers=1",
    "model.predictor_layers=1", "model.n_heads=2",
]


def load_config(*overrides):
    with initialize_config_dir(str(CONFIGS), version_base=None):
        return compose("train", overrides=list(overrides))


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture(params=["fsa", "igsm"])
def data(request):
    """Data configuration and vocabulary of one problem setting."""
    cfg = load_data_config(request.param)
    return cfg, build_vocab(cfg)
