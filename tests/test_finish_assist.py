"""Tests for finish assist and open-goal detection."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from training.finish_weight import finish_score, is_goal_open

ROOT = Path(__file__).resolve().parent.parent
FINISH = ROOT / "runtime" / "finish_assist.js"


def _run(script_body: str) -> dict:
    out = subprocess.run(
        ["node", "-e", script_body],
        capture_output=True,
        text=True,
        cwd=ROOT,
        check=True,
    )
    return json.loads(out.stdout.strip())


def test_open_goal_when_opponent_behind_ball_js():
    code = f"""
const {{ isGoalOpen }} = require({json.dumps(str(FINISH).replace(chr(92), "/"))});
const ball = {{ x: 250, y: 0 }};
const opp = {{ x: 0, y: 0 }};
console.log(JSON.stringify({{ open: isGoalOpen(ball, opp, 1, 370) }}));
"""
    out = _run(code)
    assert out["open"] is True


def test_blocked_goal_when_opponent_in_lane_js():
    code = f"""
const {{ isGoalOpen }} = require({json.dumps(str(FINISH).replace(chr(92), "/"))});
const ball = {{ x: 200, y: 0 }};
const opp = {{ x: 320, y: 0 }};
console.log(JSON.stringify({{ open: isGoalOpen(ball, opp, 1, 370) }}));
"""
    out = _run(code)
    assert out["open"] is False


def test_finish_assist_shoots_on_open_goal_js():
    code = f"""
const {{ applyFinishAssist }} = require({json.dumps(str(FINISH).replace(chr(92), "/"))});
const action = {{ dx: 0, dy: 0, kick: false }};
const self = {{ x: 248, y: 0 }};
const ball = {{ x: 250, y: 5 }};
const opp = {{ x: 50, y: 40 }};
const out = applyFinishAssist(action, self, ball, opp, 1, 370, {{ finishAssist: true }});
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out["kick"] is True
    assert out["dx"] != 0


def test_finish_assist_disabled_passes_through_js():
    code = f"""
const {{ applyFinishAssist }} = require({json.dumps(str(FINISH).replace(chr(92), "/"))});
const action = {{ dx: -1, dy: 0, kick: false }};
const self = {{ x: 248, y: 0 }};
const ball = {{ x: 250, y: 5 }};
const opp = {{ x: 50, y: 40 }};
const out = applyFinishAssist(action, self, ball, opp, 1, 370, {{ finishAssist: false }});
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out == {"dx": -1, "dy": 0, "kick": False}


def test_is_goal_open_python_when_opponent_behind():
    ball = np.array([250.0, 0.0])
    player = np.array([245.0, 0.0])
    opp = np.array([0.0, 0.0])
    assert is_goal_open(ball, opp, 370.0, attacking_red=True)
    score = finish_score(ball, player, opp, 370.0, attacking_red=True)
    assert score > 0.3


def test_finish_score_lower_when_opponent_blocks():
    ball = np.array([200.0, 0.0])
    player = np.array([195.0, 0.0])
    opp_behind = np.array([0.0, 0.0])
    opp_block = np.array([320.0, 0.0])
    open_score = finish_score(ball, player, opp_behind, 370.0, attacking_red=True)
    blocked_score = finish_score(ball, player, opp_block, 370.0, attacking_red=True)
    assert open_score > blocked_score


def test_own_goal_guard_suppresses_kick_blue_js():
    guard = ROOT / "runtime" / "own_goal_guard.js"
    code = f"""
const {{ applyOwnGoalGuard, isOwnGoalKickDanger }} = require({json.dumps(str(guard).replace(chr(92), "/"))});
const self = {{ x: 320, y: 0 }};
const ball = {{ x: 300, y: 0 }};
const danger = isOwnGoalKickDanger(self, ball, 2, 370);
const out = applyOwnGoalGuard({{ dx: 0, dy: 0, kick: true }}, self, ball, 2, 370, {{}});
console.log(JSON.stringify({{ danger, kick: out.kick, dx: out.dx }}));
"""
    out = _run(code)
    assert out["danger"] is True
    assert out["kick"] is False
    assert out["dx"] != 0


def test_own_goal_guard_allows_attack_shot_blue_js():
    guard = ROOT / "runtime" / "own_goal_guard.js"
    code = f"""
const {{ applyOwnGoalGuard, isOwnGoalKickDanger }} = require({json.dumps(str(guard).replace(chr(92), "/"))});
const self = {{ x: -310, y: 0 }};
const ball = {{ x: -300, y: 0 }};
const danger = isOwnGoalKickDanger(self, ball, 2, 370);
const out = applyOwnGoalGuard({{ dx: 0, dy: 0, kick: true }}, self, ball, 2, 370, {{}});
console.log(JSON.stringify({{ danger, kick: out.kick }}));
"""
    out = _run(code)
    assert out["danger"] is False
    assert out["kick"] is True


def test_chase_assist_when_far_and_idle_js():
    chase = ROOT / "runtime" / "chase_assist.js"
    code = f"""
const {{ applyChaseAssist }} = require({json.dumps(str(chase).replace(chr(92), "/"))});
const self = {{ x: 0, y: 0 }};
const ball = {{ x: 200, y: 40 }};
const out = applyChaseAssist({{ dx: 0, dy: 0, kick: true }}, self, ball, 1, {{ chaseAssist: true }});
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out["dx"] != 0
    assert out["dy"] != 0
    assert out["kick"] is False


def test_chase_assist_leaves_near_ball_policy_js():
    chase = ROOT / "runtime" / "chase_assist.js"
    code = f"""
const {{ applyChaseAssist }} = require({json.dumps(str(chase).replace(chr(92), "/"))});
const self = {{ x: 198, y: 38 }};
const ball = {{ x: 200, y: 40 }};
const action = {{ dx: 1, dy: 1, kick: false }};
const out = applyChaseAssist(action, self, ball, 1, {{ chaseAssist: true }});
console.log(JSON.stringify(out));
"""
    out = _run(code)
    assert out == {"dx": 1, "dy": 1, "kick": False}
