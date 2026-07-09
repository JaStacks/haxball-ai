# Training Guide

## Local training

```powershell
.\scripts\train.ps1 -Local
.\scripts\train.ps1 -Local -Iters 600 -Run
```

Or:

```powershell
python training/train_local.py --iters 600
python training/train_local.py --iters 600 --run-dir   # save under checkpoints/run_<ts>/
```

Hyperparameters live in `configs/train_default.yaml`:

| Key | Default | Description |
|-----|---------|-------------|
| `n_envs` | 512 | Parallel matches per rollout |
| `t` | 64 | Rollout length (policy steps) |
| `tick_skip` | 8 | Physics ticks per decision |
| `pool_size` | 40 | Self-play snapshot pool |
| `chase_opponent_frac` | 0.25 | Scripted pressure bots (human-prep) |
| `goalie_opponent_frac` | 0.20 | Parked keepers (finishing practice) |
| `pool_opponent_frac` | 0.55 | Past-self opponents |
| `finish_reward_coef` | 0.25 | Reward for open-goal positioning |
| `kick_finish_reward_coef` | 0.35 | Extra reward for kicking on open goal |
| `eval_opponent` | `mix` | Promote on goalie+chase composite |
| `eval_every` | 10 | Eval cadence |

Human-prep curriculum (current defaults) spends more time vs chase/self-play and less farming parked goalies. Judge readiness by live play, not goalie net alone.

Promotion uses a **averaged mix eval** (`eval_mix_repeats`) and Modal **decays** the promotion bar (`promote_bar_decay`) so one noisy spike cannot freeze `latest` for the rest of a long run.

After recording live matches (wins *or* losses), one command is enough — `-FineTune` uploads recordings itself:

```powershell
.\scripts\train.ps1 -FineTune -Shaped -Deploy
```

(`.\scripts\push_recordings.ps1` is only needed if you want to upload without fine-tuning.)

Optional PPO after that to re-stabilize in sim:

```powershell
.\scripts\train.ps1 -Iters 800 -Deploy
npm run bridge
```

### Evaluate

```powershell
python training/eval.py --model checkpoints/model.pt
python training/eval.py --league   # eval all snapshots/
```

### Export for runtime

```powershell
python -m export.export_policy
# writes runtime/policy.json
```

## Modal continuous training

One-time setup:

```powershell
modal setup
```

Train and deploy:

```powershell
.\scripts\train.ps1                    # self-play on Modal (default 600 iters)
.\scripts\train.ps1 -Iters 1200        # custom iteration count
.\scripts\train.ps1 -Deploy            # train → pull → export
.\scripts\train.ps1 -Deploy -Run       # also start the bridge
npm run deploy                         # pull latest + export (no new training)
```

Low-level equivalent:

```powershell
python -m modal run training/train_modal.py --iters 600
.\scripts\pull_checkpoint.ps1 -Export
```

Config: `configs/modal.yaml` — volume `haxball-ai-checkpoints`, scheduled job at `0 6 * * *` UTC (`modal deploy training/train_modal.py`).

### Checkpoint promotion

Each Modal run:

1. Resumes from `/models/latest/model.pt` if present
2. Trains for `iters` iterations
3. Promotes to `latest/` only if eval net vs chase **improves**
4. Copies run to `/models/snapshots/` for league eval

### Fine-tune from live recordings on Modal

Record locally (`RECORD_LIVE=1`, `npm run bridge`), then:

```powershell
.\scripts\train.ps1 -FineTune -Deploy
```

Or step by step:

```powershell
.\scripts\push_recordings.ps1
.\scripts\train.ps1 -FineTune
npm run deploy
```

Backup before fine-tune is saved on the volume as `pre_live_backup/`.

## Smoke tests

```powershell
python -m pytest tests/test_train_smoke.py -q
```

Uses `n_envs=32`, 5 iterations — completes in ~1–2 minutes on CPU.

## Learn from live human matches

The runtime can **record** what the bot sees and does vs real players. You then **fine-tune** offline (behavior cloning with win-weighting).

### 1. Enable recording

In `.env`:

```
RECORD_LIVE=1
```

### 2. Play matches

```powershell
npm run bridge
```

Join as the human opponent and play full games. Data is appended to `recordings/live_<timestamp>.jsonl` (obs vectors, actions, scores).

### 3. Fine-tune from recordings

**Only wins are used by default** — training on losses teaches the bot to play worse.

On Modal (recommended):

```powershell
.\scripts\train.ps1 -FineTune -Deploy
```

Locally:

```powershell
python training/train_from_live.py
python -m export.export_policy
```

You need at least one game where the bot wins. Options: `--blend 0.15` (default, keeps 85% original weights), `--epochs 5`, `--all-games` (not recommended).

### Notes

- This is **offline** learning — nothing updates during the match.
- Record many games (especially wins) for best results.
- Combine with self-play: `train_local.py` for bulk training, `train_from_live.py` to adapt to human play styles.
