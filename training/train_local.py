"""Local training CLI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from training.config_paths import config_path
from training.checkpoint_store import DEFAULT_CKPT_DIR, run_dir
from training.ppo_self_play import TrainConfig, train_ppo

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = config_path("train_default.yaml")


def load_config(path: Path | None = None) -> TrainConfig:
    p = path or CONFIG_PATH
    data = yaml.safe_load(p.read_text())
    return TrainConfig.from_dict(data)


def main():
    ap = argparse.ArgumentParser(description="Train HaxBall 1v1 bot locally")
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--config", type=Path, default=CONFIG_PATH)
    ap.add_argument("--out", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--run-dir", action="store_true", help="Save under checkpoints/run_<ts>/")
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw = yaml.safe_load(args.config.read_text())
    iters = args.iters or raw.get("default_iters", 600)

    out = run_dir(args.out) if args.run_dir else args.out
    print(f"Training {iters} iters | n_envs={cfg.n_envs} | out={out}")

    result = train_ppo(cfg, iters, out)
    metrics_path = out / "metrics.json"
    metrics_path.write_text(json.dumps(result.metrics, indent=2))
    print(
        f"\nDone. best net vs {cfg.eval_opponent}: +{result.best_net}. "
        f"checkpoint -> {result.checkpoint_path}"
    )


if __name__ == "__main__":
    main()
