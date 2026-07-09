"""Obs parity between Python obs_builder and JS buildObs contract."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np

from inference.obs_builder import build_obs_js_compatible

ROOT = Path(__file__).resolve().parent.parent
OBS_JS = ROOT / "runtime" / "obs.js"


def js_build_obs(fixture: dict) -> list[float]:
    script = f"""
const {{ buildObs }} = require({json.dumps(str(OBS_JS).replace(chr(92), "/"))});
const policy = {{ pos_coef: [{fixture["px"]}, {fixture["py"]}], goal_x: {fixture["goal_x"]} }};
const config = {{ flipY: {str(fixture.get("flip_y", False)).lower()} }};
const self = {{ x: {fixture["self_x"]}, y: {fixture["self_y"]}, vx: {fixture["self_vx"]}, vy: {fixture["self_vy"]} }};
const ball = {{ x: {fixture["ball_x"]}, y: {fixture["ball_y"]}, vx: {fixture["ball_vx"]}, vy: {fixture["ball_vy"]} }};
const opp = {{ x: {fixture["opp_x"]}, y: {fixture["opp_y"]}, vx: {fixture["opp_vx"]}, vy: {fixture["opp_vy"]} }};
console.log(JSON.stringify(buildObs(self, ball, opp, {fixture["team"]}, config, policy)));
"""
    out = subprocess.run(
        ["node", "-e", script],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
        check=True,
    )
    return json.loads(out.stdout.strip())


FIXTURE = {
    "self_x": 120.0,
    "self_y": -40.0,
    "self_vx": 2.5,
    "self_vy": -1.0,
    "ball_x": 50.0,
    "ball_y": 10.0,
    "ball_vx": -3.0,
    "ball_vy": 0.5,
    "opp_x": -100.0,
    "opp_y": 30.0,
    "opp_vx": 1.0,
    "opp_vy": -2.0,
    "team": 1,
    "px": 1 / 420,
    "py": 1 / 200,
    "goal_x": 370.0,
    "flip_y": False,
}


def test_obs_parity_red():
    py = build_obs_js_compatible(
        FIXTURE["self_x"],
        FIXTURE["self_y"],
        FIXTURE["self_vx"],
        FIXTURE["self_vy"],
        FIXTURE["ball_x"],
        FIXTURE["ball_y"],
        FIXTURE["ball_vx"],
        FIXTURE["ball_vy"],
        FIXTURE["opp_x"],
        FIXTURE["opp_y"],
        FIXTURE["opp_vx"],
        FIXTURE["opp_vy"],
        FIXTURE["team"],
        px=FIXTURE["px"],
        py=FIXTURE["py"],
        goal_x=FIXTURE["goal_x"],
    )
    js = np.array(js_build_obs(FIXTURE))
    np.testing.assert_allclose(py, js, rtol=0, atol=1e-9)


def test_obs_parity_blue_mirror():
    f = {**FIXTURE, "team": 2}
    py = build_obs_js_compatible(
        f["self_x"],
        f["self_y"],
        f["self_vx"],
        f["self_vy"],
        f["ball_x"],
        f["ball_y"],
        f["ball_vx"],
        f["ball_vy"],
        f["opp_x"],
        f["opp_y"],
        f["opp_vx"],
        f["opp_vy"],
        f["team"],
        px=f["px"],
        py=f["py"],
        goal_x=f["goal_x"],
    )
    js = np.array(js_build_obs(f))
    np.testing.assert_allclose(py, js, rtol=0, atol=1e-9)
