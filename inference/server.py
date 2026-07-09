"""Optional Torch WebSocket inference with tick_id request/response correlation."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import torch
import websockets
import yaml

from training.ppo_self_play import Policy, TrainConfig

ROOT = Path(__file__).resolve().parent.parent


def load_model(path: Path) -> Policy:
    cfg = TrainConfig.from_dict(yaml.safe_load((ROOT / "configs" / "train_default.yaml").read_text()))
    sd = torch.load(path, map_location="cpu", weights_only=True)
    obs_dim = sd["trunk.0.weight"].shape[1]
    model = Policy(obs_dim, cfg.hidden, cfg.depth, n_kick=cfg.kick_values)
    model.load_state_dict(sd)
    model.eval()
    return model


async def handler(websocket, model: Policy):
    async for message in websocket:
        data = json.loads(message)
        tick_id = data.get("tick_id", 0)
        obs = np.array(data["obs"], dtype=np.float32)
        with torch.no_grad():
            bins, _, _ = model.act(torch.as_tensor(obs).unsqueeze(0))
        a = bins.squeeze(0).tolist()
        await websocket.send(
            json.dumps(
                {
                    "tick_id": tick_id,
                    "dx": int(a[0]) - 1,
                    "dy": int(a[1]) - 1,
                    "kick": int(a[2]) >= 1,
                }
            )
        )


async def main(model_path: Path, host: str, port: int):
    model = load_model(model_path)
    print(f"Inference listening on {host}:{port} | model={model_path}")
    async with websockets.serve(lambda ws: handler(ws, model), host, port):
        await asyncio.Future()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=ROOT / "checkpoints" / "model.pt")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    asyncio.run(main(args.model, args.host, args.port))
