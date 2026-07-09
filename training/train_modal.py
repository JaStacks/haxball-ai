"""Modal continuous training with checkpoint volume persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import modal
import yaml

from training.config_paths import config_path, project_root

ROOT = project_root()

with open(config_path("modal.yaml")) as f:
    MODAL_CFG = yaml.safe_load(f)

volume = modal.Volume.from_name(MODAL_CFG["volume_name"], create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version=MODAL_CFG["python_version"])
    .pip_install("haxballgym>=1.0.1,<2.0.0", "torch", "numpy", "pyyaml")
    .add_local_dir(str(ROOT / "training"), remote_path="/root/training")
    .add_local_dir(str(ROOT / "configs"), remote_path="/root/configs")
)

app = modal.App(MODAL_CFG["app_name"])


def _load_train_config():
    import yaml as _yaml

    with open(config_path("train_default.yaml")) as f:
        return _yaml.safe_load(f)


@app.function(
    image=image,
    volumes={"/models": volume},
    timeout=MODAL_CFG["timeout_seconds"],
    cpu=4,
    memory=8192,
)
def train_session(iters: int = MODAL_CFG["default_iters"], resume: bool = True) -> dict:
    """Train PPO self-play; resume from /models/latest if present."""
    import sys

    sys.path.insert(0, "/root")

    from training.checkpoint_store import load_state_dict, model_path, run_dir, save_checkpoint
    from training.ppo_self_play import TrainConfig, train_ppo

    cfg = TrainConfig.from_dict(_load_train_config())
    latest = Path("/models/latest")
    run_out = run_dir(Path("/models/runs"))
    resume_state = None
    best_prev = -(10**9)

    if resume and model_path(latest).exists():
        resume_state = load_state_dict(latest)
        meta_path = latest / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            prev_opp = meta.get("eval_opponent", "chase")
            if prev_opp == cfg.eval_opponent:
                best_prev = meta.get("best_eval_net", meta.get("best_net_vs_chase", best_prev))
            else:
                print(
                    f"Eval opponent changed ({prev_opp} -> {cfg.eval_opponent}); "
                    "promotion bar reset"
                )
                best_prev = -(10**9)
        print("Resuming from /models/latest")

    best_seen = float(best_prev)
    # Decay the promotion bar each eval so one lucky spike can't freeze latest forever.
    bar_decay = float(MODAL_CFG.get("promote_bar_decay", 0.997))
    promote_hits = 0

    def promote_fn(net: float) -> bool:
        nonlocal best_seen, promote_hits
        if best_seen > -(10**8):
            best_seen *= bar_decay
        if net > best_seen:
            best_seen = float(net)
            promote_hits += 1
            return True
        return False

    result = train_ppo(
        cfg,
        iters,
        run_out,
        resume_state=resume_state,
        promote_fn=promote_fn if MODAL_CFG.get("promote_on_improve", True) else None,
    )

    # Copy this run's best into /models/latest when:
    # - promote_on_improve is off (always), or
    # - this run beat the historical bar at least once (best_seen updated), or
    # - no prior latest exists.
    should_promote_latest = True
    if MODAL_CFG.get("promote_on_improve", True) and model_path(latest).exists():
        should_promote_latest = promote_hits > 0 or (
            result.checkpoint_path is not None and float(result.best_net) > float(best_prev)
        )

    if should_promote_latest and result.checkpoint_path and model_path(run_out).exists():
        meta = json.loads((run_out / "meta.json").read_text())
        meta["best_eval_net"] = float(result.best_net)
        meta["promoted_best"] = float(best_seen)
        save_checkpoint(latest, load_state_dict(run_out), meta, also_latest=None)
        import shutil

        snap_dir = Path("/models/snapshots") / run_out.name
        snap_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_path(run_out), model_path(snap_dir))
        shutil.copy2(run_out / "meta.json", snap_dir / "meta.json")
        print(f"Promoted run best ({result.best_net:+.1f}) -> /models/latest")
    elif result.checkpoint_path:
        print(
            f"Kept existing /models/latest "
            f"(run best {result.best_net:+.1f} did not clear promotion bar {best_prev:+.1f})"
        )
        import shutil

        snap_dir = Path("/models/snapshots") / run_out.name
        snap_dir.mkdir(parents=True, exist_ok=True)
        if model_path(run_out).exists():
            shutil.copy2(model_path(run_out), model_path(snap_dir))
            if (run_out / "meta.json").exists():
                shutil.copy2(run_out / "meta.json", snap_dir / "meta.json")

    metrics_file = run_out / "metrics.json"
    metrics_file.write_text(json.dumps(result.metrics, indent=2))

    summary = {
        "run": run_out.name,
        "best_eval_net": result.best_net,
        "eval_opponent": _load_train_config().get("eval_opponent", "goalie"),
        "promoted_best": best_seen,
        "checkpoint": str(result.checkpoint_path) if result.checkpoint_path else None,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    (run_out / "summary.json").write_text(json.dumps(summary, indent=2))
    volume.commit()
    print(json.dumps(summary, indent=2))
    return summary


@app.function(image=image, volumes={"/models": volume}, timeout=600, cpu=2)
def eval_session(model_subpath: str = "latest") -> dict:
    import sys

    sys.path.insert(0, "/root")

    from training.checkpoint_store import model_path
    from training.eval import load_config, load_policy
    from training.ppo_self_play import eval_vs_opponent

    cfg = load_config()
    ckpt = Path("/models") / model_subpath
    if not model_path(ckpt).exists():
        raise FileNotFoundError(f"No model at /models/{model_subpath}/model.pt")
    model = load_policy(model_path(ckpt), cfg)
    opp = cfg.eval_opponent
    rg, bg = eval_vs_opponent(model, cfg, opp)
    out = {"model": model_subpath, "eval_opponent": opp, "red_goals": rg, "blue_goals": bg, "net": rg - bg}
    print(out)
    return out


@app.function(
    image=image,
    volumes={"/models": volume},
    timeout=1800,
    cpu=2,
    memory=4096,
)
def fine_tune_live(
    epochs: int = 5,
    lr: float = 3e-5,
    batch_size: int = 256,
    blend: float = 0.15,
    wins_only: bool = True,
    shaped: bool = False,
    reward_top_pct: float = 0.3,
    min_reward: float = 0.0,
) -> dict:
    """Fine-tune /models/latest from JSONL recordings in /models/recordings/."""
    import shutil
    import sys

    sys.path.insert(0, "/root")

    from training.stadium_obs import stadium_obs_params
    from training.checkpoint_store import load_state_dict, model_path, read_meta, save_checkpoint
    from training.live_dataset import ObsParams, load_recordings, stack_episodes, summarize_recordings
    from training.ppo_self_play import Policy
    from training.train_from_live import train_bc

    latest = Path("/models/latest")
    backup = Path("/models/pre_live_backup")
    rec_dir = Path("/models/recordings")

    if model_path(latest).exists():
        backup.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model_path(latest), model_path(backup))
        if (latest / "meta.json").exists():
            shutil.copy2(latest / "meta.json", backup / "meta.json")
        print(f"Backed up latest -> {backup}")

    if shaped:
        wins_only = False
        blend = 0.03 if blend == 0.15 else blend
        lr = 1e-5 if lr == 3e-5 else lr

    episodes = load_recordings(rec_dir, wins_only=wins_only)
    if not episodes:
        stats = summarize_recordings(rec_dir)
        if wins_only and stats["games"] > 0:
            raise FileNotFoundError(
                f"No winning games in {stats['games']} recorded game(s) "
                f"({stats['wins']} wins, {stats['losses']} losses, {stats['ties']} ties). "
                "Win at least one match vs the bot, or re-run with --shaped "
                "(high-reward ticks from all games) or --all-games (not recommended)."
            )
        raise FileNotFoundError(
            f"No usable recordings in {rec_dir} ({stats['games']} games, {stats['ticks']} ticks). "
            f"Upload with: modal volume put {MODAL_CFG['volume_name']} recordings/ recordings/"
        )

    meta = read_meta(latest)
    stadium = str(meta.get("stadium", "classic"))
    pos_coef, goal_x, _ = stadium_obs_params(stadium)
    obs_params = ObsParams(goal_x=goal_x, px=float(pos_coef[0]), py=float(pos_coef[1]))
    obs, bins, weights = stack_episodes(
        episodes,
        obs_params,
        shaped=shaped,
        reward_top_pct=reward_top_pct,
        min_reward=min_reward,
    )
    model = Policy(
        int(meta.get("obs_dim", obs.shape[1])),
        hidden=int(meta.get("hidden", 256)),
        depth=int(meta.get("depth", 2)),
        n_kick=int(meta.get("kick_values", 2)),
    )
    model.load_state_dict(load_state_dict(latest))
    base_state = {k: v.clone() for k, v in model.state_dict().items()}

    loss = train_bc(
        obs,
        bins,
        weights,
        model=model,
        base_state=base_state,
        blend=blend,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
    )

    meta = {
        **meta,
        "fine_tuned_from_live": True,
        "live_shaped": shaped,
        "live_games": len(episodes),
        "live_ticks": len(obs),
        "live_bc_loss": loss,
        "live_blend": blend,
    }
    save_checkpoint(latest, model.state_dict(), meta)
    volume.commit()

    summary = {
        "live_games": len(episodes),
        "live_ticks": len(obs),
        "live_bc_loss": loss,
        "checkpoint": str(model_path(latest)),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    print(json.dumps(summary, indent=2))
    return summary


@app.function(
    image=image,
    volumes={"/models": volume},
    timeout=MODAL_CFG["timeout_seconds"],
    schedule=modal.Cron(MODAL_CFG["schedule_cron"]),
    cpu=4,
    memory=8192,
)
def scheduled_train():
    return train_session.remote(iters=MODAL_CFG["default_iters"], resume=True)


@app.local_entrypoint()
def main(
    iters: int = MODAL_CFG["default_iters"],
    resume: bool = True,
    fine_tune: bool = False,
    shaped: bool = False,
    epochs: int = 5,
    blend: float = 0.15,
    reward_top_pct: float = 0.3,
    all_games: bool = False,
):
    if fine_tune:
        fine_tune_live.remote(
            epochs=epochs,
            blend=blend,
            shaped=shaped,
            reward_top_pct=reward_top_pct,
            wins_only=not all_games,
        )
    else:
        train_session.remote(iters=iters, resume=resume)
