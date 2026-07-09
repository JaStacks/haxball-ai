"""Export trained PPO checkpoint to policy.json for Node runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = ROOT / "checkpoints" / "model.pt"
DEFAULT_OUT = ROOT / "runtime" / "policy.json"


from training.stadium_obs import stadium_obs_params


def resolve(arg: str | None) -> tuple[Path, dict]:
    if arg is None:
        meta_path = ROOT / "checkpoints" / "meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return DEFAULT_CKPT, meta
    p = Path(arg)
    if p.suffix == ".pt":
        sd_path = p if p.is_absolute() else (ROOT / p)
        meta_path = sd_path.parent / "meta.json"
    else:
        run = ROOT / "checkpoints" / arg
        sd_path = run / "model_final.pt"
        if not sd_path.exists():
            sd_path = run / "model.pt"
        meta_path = run / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return sd_path, meta


def export_checkpoint(sd_path: Path, meta: dict, stadium_override: str | None = None) -> dict:
    sd = torch.load(sd_path, map_location="cpu", weights_only=True)
    obs_dim = meta.get("obs_dim") or sd["trunk.0.weight"].shape[1]
    depth = sum(1 for k in sd if k.startswith("trunk.") and k.endswith(".weight"))
    if obs_dim != 16 or depth != 2:
        raise SystemExit(
            f"Refusing export: runtime expects obs_dim=16 depth=2, got obs_dim={obs_dim} depth={depth}."
        )

    stadium = stadium_override or meta.get("stadium") or "classic"
    pos_coef, goal_x, hbs = stadium_obs_params(stadium)

    def mat(key):
        return {"w": sd[f"{key}.weight"].tolist(), "b": sd[f"{key}.bias"].tolist()}

    name = sd_path.parent.name if sd_path.name == "model_final.pt" else sd_path.stem
    if name in ("checkpoints", ""):
        name = sd_path.stem

    return {
        "obs_dim": obs_dim,
        "name": name,
        "stadium_name": stadium,
        "pos_coef": pos_coef,
        "goal_x": goal_x,
        "stadium_hbs": hbs,
        "trunk0": mat("trunk.0"),
        "trunk2": mat("trunk.2"),
        "head_x": mat("head_x"),
        "head_y": mat("head_y"),
        "head_k": mat("head_k"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=None)
    ap.add_argument("--stadium", default=None)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    sd_path, meta = resolve(args.ckpt)
    policy = export_checkpoint(sd_path, meta, args.stadium)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(policy))
    print(
        f"wrote {args.out} from {sd_path} | obs_dim={policy['obs_dim']} "
        f"stadium={policy['stadium_name']} goal_x={policy['goal_x']:.0f}"
    )


if __name__ == "__main__":
    main()
