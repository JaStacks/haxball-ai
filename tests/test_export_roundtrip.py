"""Export policy.json schema validation."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import yaml

from export.export_policy import export_checkpoint
from training.checkpoint_store import write_meta
from training.ppo_self_play import Policy, TrainConfig, train_ppo

ROOT = Path(__file__).resolve().parent.parent


def test_export_roundtrip(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "train_default.yaml").read_text())
    cfg = TrainConfig.from_dict({**raw, "n_envs": 16, "eval_every": 1})
    out = tmp_path / "ckpt"
    train_ppo(cfg, 2, out)

    sd_path = out / "model.pt"
    meta = json.loads((out / "meta.json").read_text())
    policy = export_checkpoint(sd_path, meta)

    assert policy["obs_dim"] == 16
    assert "trunk0" in policy and "head_x" in policy
    assert len(policy["pos_coef"]) == 2
    assert policy["goal_x"] > 0

    out_json = tmp_path / "policy.json"
    out_json.write_text(json.dumps(policy))
    loaded = json.loads(out_json.read_text())
    assert loaded["obs_dim"] == 16
