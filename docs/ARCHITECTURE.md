# Architecture

## Layers

```
runtime/bridge.js
    → runtime/obs.js + runtime/policy.js
    → export/export_policy.py
    → training/ppo_self_play.py
    → haxballgym
    → haxball_core (Rust)
```

Dependency direction is one-way: runtime never imports training; export reads checkpoints only.

## Training tier

- **Engine:** `haxballgym.make_default_env(n_envs, 1, 1)` — batched 1v1 classic
- **Algorithm:** Custom Torch PPO + GAE + 80/20 self-play snapshot pool (ported from HaxballGym)
- **Obs:** 16-dim goal-relative `DefaultObs` (side-aware x-mirror for blue)
- **Action:** `{dx, dy, kick}` discrete heads, `tick_skip=8`

Local training writes to `checkpoints/`. Modal training uses volume `haxball-ai-checkpoints` with:

- `/models/latest/` — promoted best checkpoint
- `/models/runs/run_<ts>/` — per-session artifacts
- `/models/snapshots/` — rolling pool for league eval

## Export tier

`export/export_policy.py` converts `model.pt` → `runtime/policy.json` (weights + `pos_coef`, `goal_x`, optional stadium). Runtime performs MLP forward pass in pure JS — no Python required in production.

## Runtime tier (dual browser)

| Process | Role |
|---------|------|
| `runtime/host/host.js` | Puppeteer + official headless API; emits ball + disc state |
| `runtime/player/player.js` | Joins room; CDP keyboard (`Arrow*` + `x`) |
| `runtime/bridge.js` | Obs build → policy → action keys |

Optional dev path: `USE_TORCH_INFERENCE=1` + `inference/server.py` WebSocket with `tick_id` correlation.

## Data contract invariants

1. Obs must match `DefaultObs` (16 dims, blue x-mirror)
2. Action mirroring: world `dx = sx * policy_dx` where `sx = -1` for blue
3. Policy decisions every `TICK_SKIP` physics ticks (default 8)
4. Export refuses checkpoints with `obs_dim != 16` or `depth != 2`

## Alternative runtime

[HaxballGym headless-bot](https://github.com/HaxballGym/HaxballGym/tree/master/headless-bot) uses `node-haxball` + `fakeSendPlayerInput` — lower latency, single process. See [RUNTIME.md](RUNTIME.md).
