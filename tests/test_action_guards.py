"""Tests for runtime action_guards.js."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GUARDS = ROOT / "runtime" / "action_guards.js"


def _run(script_body: str) -> dict:
    out = subprocess.run(
        ["node", "-e", script_body],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    return json.loads(out.stdout.strip())


def test_default_passes_policy_unchanged():
    code = f"""
const {{ applyActionGuards, BLUE }} = require({json.dumps(str(GUARDS).replace(chr(92), "/"))});
const action = {{ dx: 1, dy: 0, kick: true }};
const self = {{ x: 277.5, y: 0, vx: 0, vy: 0 }};
const ball = {{ x: 0, y: 0, vx: 0, vy: 0 }};
const out = applyActionGuards(action, self, ball, BLUE, 370, {{ actionGuards: false }}, {{}});
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out == {"dx": 1, "dy": 0, "kick": True}


def test_scripted_defend_when_guards_enabled():
    code = f"""
const {{ applyActionGuards, BLUE }} = require({json.dumps(str(GUARDS).replace(chr(92), "/"))});
const action = {{ dx: 0, dy: 0, kick: true }};
const self = {{ x: 277.5, y: 0, vx: 0, vy: 0 }};
const ball = {{ x: 0, y: 0, vx: 0, vy: 0 }};
const out = applyActionGuards(action, self, ball, BLUE, 370, {{ actionGuards: true }}, {{}});
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out["dx"] == 1
    assert out["kick"] is False
