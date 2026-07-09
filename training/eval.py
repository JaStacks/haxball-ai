"""Evaluate a checkpoint vs chase bot and optional snapshot league."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from training.checkpoint_store import DEFAULT_CKPT_DIR, list_snapshots, model_path
from training.ppo_self_play import Policy, TrainConfig, eval_vs_chase, eval_vs_opponent


from training.config_paths import config_path


def load_config() -> TrainConfig:
    return TrainConfig.from_dict(yaml.safe_load(config_path("train_default.yaml").read_text()))


def load_policy(ckpt_path: Path, cfg: TrainConfig) -> Policy:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    obs_dim = sd["trunk.0.weight"].shape[1]
    model = Policy(obs_dim, cfg.hidden, cfg.depth, n_kick=cfg.kick_values)
    model.load_state_dict(sd)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=DEFAULT_CKPT_DIR / "model.pt")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument(
        "--opponent",
        choices=("chase", "goalie", "mix"),
        default=None,
        help='Scripted opponent (default: config eval_opponent). "mix" reports both goalie+chase and a weighted composite.',
    )
    ap.add_argument("--league", action="store_true", help="Eval all snapshots in checkpoints/snapshots/")
    args = ap.parse_args()

    cfg = load_config()
    if args.league:
        snap_dir = DEFAULT_CKPT_DIR / "snapshots"
        paths = list_snapshots(snap_dir, limit=50)
        if not paths:
            print("No snapshots found.")
            return
        opp = args.opponent or cfg.eval_opponent
        for d in paths:
            m = load_policy(model_path(d), cfg)
            rg, bg = eval_vs_opponent(m, cfg, opp, steps=args.steps)
            print(f"{d.name}: vs {opp} {rg}:{bg} (net {rg - bg:+d})")
        return

    model = load_policy(args.model, cfg)
    opp = args.opponent or cfg.eval_opponent
    if opp == "mix":
        from training.ppo_self_play import eval_vs_mix

        out = eval_vs_mix(model, cfg, steps=args.steps)
        print(
            f"vs mix net {out['net_mix']:+.1f} | "
            f"goalie {out['goalie']['red_goals']}:{out['goalie']['blue_goals']} (net {out['goalie']['net']:+d}) | "
            f"chase {out['chase']['red_goals']}:{out['chase']['blue_goals']} (net {out['chase']['net']:+d})"
        )
    else:
        rg, bg = eval_vs_opponent(model, cfg, opp, steps=args.steps)
        print(f"vs {opp} {rg}:{bg} (net {rg - bg:+d})")


if __name__ == "__main__":
    main()
