# Contributing

## Invariants (do not break)

1. **Observation symmetry** — Blue team obs must x-mirror to match `DefaultObs` (see `runtime/obs.js` and `inference/obs_builder.py`). Run `pytest tests/test_obs_parity.py` after changes.

2. **Action mirroring** — World movement uses `dx = sx * policy_dx` where `sx = -1` for blue (`runtime/bridge.js`).

3. **Tick skip** — Training and runtime must use the same `TICK_SKIP` (default 8).

4. **Export guard** — `export/export_policy.py` refuses non-16-dim or non-depth-2 checkpoints until runtime supports them.

5. **Dependency direction** — `runtime → export → training → haxballgym → haxball_core`. No reverse imports.

## Development

```powershell
uv sync --extra dev
npm install
uv run pytest
uv run training/train_local.py --iters 10
```

## Pull requests

- Keep training changes and runtime obs changes in sync
- Add tests for new obs/reward/action shapes
- Do not commit `.env`, checkpoints, or `runtime/policy.json`
