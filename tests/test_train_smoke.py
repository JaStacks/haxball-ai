"""Smoke test: short training run saves a checkpoint."""

from __future__ import annotations

from pathlib import Path

import yaml

from training.checkpoint_store import model_path
from training.ppo_self_play import TrainConfig, train_ppo

ROOT = Path(__file__).resolve().parent.parent


def test_train_smoke(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "train_default.yaml").read_text())
    cfg = TrainConfig.from_dict({**raw, "n_envs": 32, "eval_every": 2, "snapshot_every": 2})
    out = tmp_path / "smoke"
    result = train_ppo(cfg, 5, out)
    assert result.metrics
    assert model_path(out).exists() or result.checkpoint_path is not None
