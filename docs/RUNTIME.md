# Runtime Guide

## Dual-browser stack (default)

The bridge orchestrates three processes:

1. **Host** — headless room on `haxball.com/headless` (`noPlayer: true`)
2. **Player** — visible browser joins room; bot inputs via CDP keyboard
3. **Bridge** — reads host ticks, runs policy, sends keys to player

### Setup

```powershell
copy .env.example .env
# Set HEADLESS_TOKEN from https://www.haxball.com/headlesstoken (expires in minutes)

npm run deploy          # pull latest model from Modal + export
npm run bridge          # start the bot when ready
# or, if you already have checkpoints\model.pt locally:
.\scripts\run_bot.ps1
```

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `HEADLESS_TOKEN` | — | Required headless token |
| `ROOM_NAME` | Haxball AI Bot | Private room name |
| `ROOM_PASS` | bot | Room password |
| `TICK_SKIP` | 8 | Must match training |
| `FLIP_Y` | 0 | Set `1` if bot moves up/down inverted |
| `BOT_TEAM` | 2 (Blue) | Team the AI plays |
| `POLICY_MODE` | argmax | `argmax` (deterministic) or `sample` (stochastic) |
| `POLICY_TEMP` | 0.9 | Sampling temperature (only for `POLICY_MODE=sample`) |
| `ACTION_HOLD_TICKS` | 0 | Hold last action N ticks to reduce jitter (use 2–4 with sampling) |
| `USE_TORCH_INFERENCE` | 0 | Use Python WS instead of policy.json |

### VPS / Chrome

On Chrome 78+ VPS hosts, WebRTC requires:

```
--disable-features=WebRtcHideLocalIpsWithMdns
```

Already set in `host.js` and `player.js` launch args.

### Troubleshooting

| Symptom | Fix |
|---------|-----|
| Bot runs wrong direction | Try `FLIP_Y=1` |
| Invalid token | Refresh at headlesstoken URL |
| Bot stands still | Ensure `runtime/policy.json` exists; check bridge logs |
| Bot plays poorly | Retrain or fine-tune — runtime is model-only (no scripted assists) |
| Obs mismatch | Re-export after training; obs_dim must be 16 |

## Optional: Torch WebSocket inference

Dev path using live Torch model instead of JSON weights:

```powershell
python inference/server.py --model checkpoints/model.pt
$env:USE_TORCH_INFERENCE="1"
npm run bridge
```

Uses `tick_id` request/response to avoid race conditions at 60 Hz.

## Alternative: node-haxball (HaxballGym headless-bot)

HaxballGym ships a proven single-process bot using `node-haxball` and `fakeSendPlayerInput`. Lower latency than dual-browser CDP. Not bundled here, but compatible with the same `policy.json` export format.

Reference: https://github.com/HaxballGym/HaxballGym/tree/master/headless-bot

## Flow diagram

```
Host (headless API)  ──tick state──►  Bridge  ──obs──►  policy.json
                                         │
Player (CDP keys)    ◄──action keys──────┘
```

Human joins the room link as the opposing team. First joiner on `BOT_TEAM` slot is the player browser (bot); second joiner is the human admin.
