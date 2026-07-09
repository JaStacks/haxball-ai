"""Debug policy actions at kickoff / chase for live bot."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from training.stadium_obs import stadium_obs_params
from inference.obs_builder import build_obs_js_compatible

ROOT = Path(__file__).resolve().parent.parent


def policy_act(obs) -> dict:
    script = f"""
const fs = require('fs');
const P = JSON.parse(fs.readFileSync({json.dumps(str(ROOT / "runtime" / "policy.json"))}, 'utf8'));
function linear(x, layer) {{
  const out = new Array(layer.b.length);
  for (let i = 0; i < out.length; i++) {{
    let sum = layer.b[i];
    for (let j = 0; j < x.length; j++) sum += layer.w[i][j] * x[j];
    out[i] = sum;
  }}
  return out;
}}
const tanh = (a) => a.map(Math.tanh);
const argmax = (a) => a.reduce((best, v, i, arr) => (v > arr[best] ? i : best), 0);
const obs = {json.dumps(obs.tolist())};
let h = tanh(linear(obs, P.trunk0));
h = tanh(linear(h, P.trunk2));
console.log(JSON.stringify({{
  dx: argmax(linear(h, P.head_x)) - 1,
  dy: argmax(linear(h, P.head_y)) - 1,
  kick: argmax(linear(h, P.head_k)) >= 1,
}}));
"""
    out = subprocess.run(["node", "-e", script], capture_output=True, text=True, cwd=ROOT, check=True)
    return json.loads(out.stdout.strip())


def world_keys(action: dict, team: int) -> tuple[int, int]:
    sx = 1 if team == 1 else -1
    wdx = sx * action["dx"]
    wdy = action["dy"]
    return wdx, wdy


def main():
    pos_coef, goal_x, _ = stadium_obs_params("classic")
    px, py = pos_coef[0], pos_coef[1]
    team = 2  # blue bot

    print("=== kickoff chase (ball at 0,30) ===")
    for sx in [277, 200, 150, 100, 50, 20, 5]:
        obs = build_obs_js_compatible(
            sx, 0, 0, 0, 0, 30, 0, 0, -277, 0, 0, 0, team, px=px, py=py, goal_x=goal_x
        )
        a = policy_act(obs)
        wdx, wdy = world_keys(a, team)
        toward = (wdx == -1 and sx > 0) and (wdy == 1 and 30 > 0)
        print(f"  self_x={sx:3d}  policy={a}  world=({wdx},{wdy})  toward_ball={toward}")

    print("\n=== after overshooting (self past ball) ===")
    for sx in [-20, 0, 50]:
        obs = build_obs_js_compatible(
            sx, 0, 0, 0, 0, 30, 0, 0, -277, 0, 0, 0, team, px=px, py=py, goal_x=goal_x
        )
        a = policy_act(obs)
        wdx, wdy = world_keys(a, team)
        print(f"  self_x={sx:3d}  policy={a}  world=({wdx},{wdy})")


if __name__ == "__main__":
    main()

    print("\n=== live recording tick 8 ===")
    pos_coef, goal_x, _ = stadium_obs_params("classic")
    px, py = pos_coef[0], pos_coef[1]
    live_obs = [
        -0.6306818181818181,
        0,
        0,
        0,
        0.6306818181818181,
        0,
        0,
        0,
        1.471590909090909,
        0,
        -0.2102272727272727,
        0,
        1.2613636363636362,
        0,
        0,
        0,
    ]
    import numpy as np

    a = policy_act(np.array(live_obs, dtype=np.float64))
    print("policy", a, "world", world_keys(a, 2))

    print("\n=== live recording stuck tick 152 ===")
    stuck_obs = [
        -0.20454545454545453,
        0,
        -0.0003206106864442296,
        0,
        0.20454545454545453,
        0,
        0,
        0,
        1.0454545454545454,
        0,
        -0.6363636363636364,
        0,
        0.8352272727272727,
        0,
        0,
        0,
    ]
    a2 = policy_act(np.array(stuck_obs, dtype=np.float64))
    print("policy", a2, "world", world_keys(a2, 2))
    self_x = -stuck_obs[0] / px
    ball_x = self_x - stuck_obs[4] / px
    print(f"decoded self_x={self_x:.1f} ball_x={ball_x:.1f}")

