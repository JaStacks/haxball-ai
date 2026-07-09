"""Tests for runtime play_assist.js (open-play phases)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAY = ROOT / "runtime" / "play_assist.js"


def _run(script_body: str) -> dict:
    out = subprocess.run(
        ["node", "-e", script_body],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    return json.loads(out.stdout.strip())


def test_play_assist_defends_when_threatened_js():
    code = f"""
const {{ applyPlayAssist }} = require({json.dumps(str(PLAY).replace(chr(92), "/"))});
const self = {{ x: 200, y: 0, vx: 0, vy: 0 }};
const ball = {{ x: 300, y: 0 }};
const opp = {{ x: 310, y: 0 }};
const out = applyPlayAssist({{ dx: 0, dy: 0, kick: true }}, self, ball, 2, 370, {{ playAssist: true }}, {{}}, opp);
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out["dx"] != 0
    assert out["kick"] is False


def test_play_assist_chases_midfield_ball_blue_js():
    code = f"""
const {{ applyPlayAssist }} = require({json.dumps(str(PLAY).replace(chr(92), "/"))});
const self = {{ x: 277.5, y: 0, vx: 0, vy: 0 }};
const ball = {{ x: 0, y: 0 }};
const out = applyPlayAssist({{ dx: 0, dy: 0, kick: true }}, self, ball, 2, 370, {{ playAssist: true }}, {{}});
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out["dx"] == 1
    assert out["kick"] is False


def test_play_assist_chases_loose_ball_js():
    code = f"""
const {{ applyPlayAssist }} = require({json.dumps(str(PLAY).replace(chr(92), "/"))});
const self = {{ x: 0, y: 0, vx: 0, vy: 0 }};
const ball = {{ x: 200, y: 40 }};
const out = applyPlayAssist({{ dx: 0, dy: 0, kick: true }}, self, ball, 1, 370, {{ playAssist: true }}, {{}});
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out["dx"] != 0
    assert out["dy"] != 0
    assert out["kick"] is False


def test_play_assist_carries_toward_goal_js():
    code = f"""
const {{ applyPlayAssist }} = require({json.dumps(str(PLAY).replace(chr(92), "/"))});
const self = {{ x: 248, y: 0, vx: 0, vy: 0 }};
const ball = {{ x: 250, y: 0 }};
const out = applyPlayAssist({{ dx: 0, dy: 0, kick: true }}, self, ball, 1, 370, {{ playAssist: true }}, {{}});
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out["dx"] == 1
    assert out["kick"] is False


def test_play_assist_disabled_passes_through_js():
    code = f"""
const {{ applyPlayAssist }} = require({json.dumps(str(PLAY).replace(chr(92), "/"))});
const self = {{ x: 0, y: 0, vx: 0, vy: 0 }};
const ball = {{ x: 200, y: 40 }};
const action = {{ dx: -1, dy: 0, kick: true }};
const out = applyPlayAssist(action, self, ball, 1, 370, {{ playAssist: false }}, {{}});
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out == {"dx": -1, "dy": 0, "kick": True}
