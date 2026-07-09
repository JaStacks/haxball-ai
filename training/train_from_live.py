"""Fine-tune policy from live human match recordings (behavior cloning)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from training.stadium_obs import stadium_obs_params
from training.checkpoint_store import DEFAULT_CKPT_DIR, load_state_dict, model_path, read_meta, save_checkpoint
from training.live_dataset import DEFAULT_RECORDINGS_DIR, ObsParams, load_recordings, stack_episodes
from training.ppo_self_play import Policy

DEVICE = torch.device("cpu")


def train_bc(
    obs: np.ndarray,
    bins: np.ndarray,
    weights: np.ndarray,
    *,
    model: Policy,
    base_state: dict | None = None,
    blend: float = 0.0,
    epochs: int = 5,
    batch_size: int = 256,
    lr: float = 3e-5,
) -> float:
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    n = len(obs)
    rng = np.random.default_rng(0)
    last_loss = 0.0

    obs_t = torch.as_tensor(obs, dtype=torch.float32)
    bins_t = torch.as_tensor(bins, dtype=torch.long)
    w_t = torch.as_tensor(weights, dtype=torch.float32)

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(n)
        losses = []
        for start in range(0, n, batch_size):
            idx = torch.as_tensor(perm[start : start + batch_size])
            bo, bb, bw = obs_t[idx], bins_t[idx], w_t[idx]
            lx, ly, lk, _ = model(bo)
            ce = (
                F.cross_entropy(lx, bb[:, 0], reduction="none")
                + F.cross_entropy(ly, bb[:, 1], reduction="none")
                + F.cross_entropy(lk, bb[:, 2], reduction="none")
            )
            loss = (ce * bw).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            losses.append(float(loss.detach()))
        last_loss = float(np.mean(losses))
        print(f"epoch {epoch:3d}/{epochs} | bc_loss {last_loss:.4f}")

    if base_state is not None and blend > 0:
        blended = {}
        for k, v in model.state_dict().items():
            blended[k] = (1 - blend) * base_state[k] + blend * v
        model.load_state_dict(blended)
        print(f"blended {blend:.0%} fine-tune + {1 - blend:.0%} original weights")

    return last_loss


def main():
    ap = argparse.ArgumentParser(description="Fine-tune from live match recordings")
    ap.add_argument("--recordings", type=Path, default=DEFAULT_RECORDINGS_DIR)
    ap.add_argument("--model", type=Path, default=DEFAULT_CKPT_DIR)
    ap.add_argument("--out", type=Path, default=None, help="Output checkpoint dir (default: overwrite --model)")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--min-ticks", type=int, default=8)
    ap.add_argument("--all-games", action="store_true", help="Include losses (default: wins only)")
    ap.add_argument("--blend", type=float, default=None, help="Mix fine-tuned weights into original")
    ap.add_argument("--shaped", action="store_true", help="Train on high-reward tick segments only")
    ap.add_argument("--reward-top-pct", type=float, default=0.3, help="Top fraction of ticks per episode (shaped)")
    ap.add_argument("--min-reward", type=float, default=0.0, help="Absolute reward floor (shaped)")
    args = ap.parse_args()

    shaped = args.shaped
    blend = args.blend if args.blend is not None else (0.03 if shaped else 0.15)
    lr = args.lr if args.lr != 3e-5 or not shaped else 1e-5
    wins_only = False if shaped else not args.all_games

    episodes = load_recordings(args.recordings, min_ticks=args.min_ticks, wins_only=wins_only)
    if not episodes:
        hint = "Record with RECORD_LIVE=1 or export from tick store."
        if wins_only:
            raise SystemExit(
                f"No winning games in {args.recordings}. {hint} Or use --shaped / --all-games."
            )
        raise SystemExit(f"No recordings in {args.recordings}. {hint}")

    meta = read_meta(args.model)
    stadium = str(meta.get("stadium", "classic"))
    pos_coef, goal_x, _ = stadium_obs_params(stadium)
    obs_params = ObsParams(
        goal_x=goal_x,
        px=float(pos_coef[0]),
        py=float(pos_coef[1]),
    )
    obs, bins, weights = stack_episodes(
        episodes,
        obs_params,
        shaped=shaped,
        reward_top_pct=args.reward_top_pct,
        min_reward=args.min_reward,
    )
    total_ticks = len(obs)
    wins = sum(1 for e in episodes if e.bot_goals > e.opp_goals)
    mode = "shaped" if shaped else "classic"
    print(
        f"[{mode}] {len(episodes)} games -> {total_ticks} training ticks "
        f"({wins} wins, blend={blend}, lr={lr})"
    )

    obs_dim = int(meta.get("obs_dim", obs.shape[1]))
    if obs_dim != obs.shape[1]:
        raise SystemExit(f"obs_dim mismatch: checkpoint {obs_dim}, recordings {obs.shape[1]}")

    model = Policy(
        obs_dim,
        hidden=int(meta.get("hidden", 256)),
        depth=int(meta.get("depth", 2)),
        n_kick=int(meta.get("kick_values", 2)),
    ).to(DEVICE)
    model.load_state_dict(load_state_dict(args.model))
    base_state = {k: v.clone() for k, v in model.state_dict().items()}

    loss = train_bc(
        obs,
        bins,
        weights,
        model=model,
        base_state=base_state,
        blend=blend,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=lr,
    )

    out_dir = args.out or args.model
    meta = {
        **meta,
        "fine_tuned_from_live": True,
        "live_shaped": shaped,
        "live_games": len(episodes),
        "live_ticks": total_ticks,
        "live_bc_loss": loss,
        "live_blend": blend,
    }
    save_checkpoint(out_dir, model.state_dict(), meta)
    print(f"\nSaved fine-tuned checkpoint -> {model_path(out_dir)}")
    print("Export and reload: python -m export.export_policy")


if __name__ == "__main__":
    main()
