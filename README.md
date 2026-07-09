# Haxball AI

Open-source continuous training stack for HaxBall 1v1 bots.

Built on [HaxballGym](https://github.com/HaxballGym/HaxballGym) (`haxball-core` physics, verified to 1e-9 fidelity), with:

- **Local + Modal training** — PPO self-play with snapshot pool and checkpoint promotion
- **Policy export** — Torch checkpoint → `runtime/policy.json`
- **Dual-browser runtime** — headless host reads state; player client sends CDP keyboard input

## Quick start

### Prerequisites

- Python 3.12+
- Node.js 18+
- Rust toolchain (only if building `haxball-core` from source; PyPI wheels usually suffice)

### Setup

```powershell
cd Desktop\haxball-ai
.\scripts\setup.ps1
```

### Train locally

```powershell
.\scripts\train.ps1 -Local
.\scripts\train.ps1 -Local -Iters 600 -Run    # train, export, play
```

Or directly:

```powershell
python training/train_local.py --iters 600
python -m export.export_policy
```

### Train on Modal

```powershell
modal setup
.\scripts\train.ps1                           # 600 iters on Modal
.\scripts\train.ps1 -Deploy                     # train, pull, export
.\scripts\train.ps1 -Deploy -Run                # also start the bridge
```

### Run bot (when ready)

```powershell
npm run deploy          # pull from Modal + export only
npm run bridge          # start the bot
.\scripts\run_bot.ps1   # use local checkpoint (no Modal pull)
```

The bridge spawns a headless host (room link printed) and a player browser controlled by the policy. Join the room as the human opponent.

## Project layout

| Path | Purpose |
|------|---------|
| `training/` | PPO self-play, local/Modal trainers, eval |
| `export/` | Checkpoint → `policy.json` |
| `runtime/` | Dual-browser host + player + bridge |
| `inference/` | Optional Torch WebSocket server (dev) |
| `configs/` | Training and Modal YAML |
| `docs/` | Architecture, training, runtime guides |

## Docs

- [Architecture](docs/ARCHITECTURE.md)
- [Training](docs/TRAINING.md)
- [Runtime](docs/RUNTIME.md)

## License

MIT — see [LICENSE](LICENSE). HaxBall is created by Mario Carbajal; this project is independent and not affiliated with him.
