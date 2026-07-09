"""Python DefaultObs builder mirroring runtime/obs.js for parity tests."""

from __future__ import annotations

import numpy as np

VS = 1 / 10
RED = 1
BLUE = 2


def build_obs_js_compatible(
    self_x: float,
    self_y: float,
    self_vx: float,
    self_vy: float,
    ball_x: float,
    ball_y: float,
    ball_vx: float,
    ball_vy: float,
    opp_x: float,
    opp_y: float,
    opp_vx: float,
    opp_vy: float,
    team: int,
    *,
    px: float = 1 / 420,
    py: float = 1 / 200,
    goal_x: float = 370,
    flip_y: bool = False,
) -> np.ndarray:
    """Match runtime/obs.js buildObs()."""
    fy = -1 if flip_y else 1
    sx = 1 if team == RED else -1
    target_x = goal_x if team == RED else -goal_x
    return np.array(
        [
            sx * self_x * px,
            self_y * fy * py,
            sx * self_vx * VS,
            self_vy * fy * VS,
            sx * (ball_x - self_x) * px,
            (ball_y - self_y) * fy * py,
            sx * ball_vx * VS,
            ball_vy * fy * VS,
            sx * (target_x - self_x) * px,
            -self_y * fy * py,
            sx * (-target_x - self_x) * px,
            -self_y * fy * py,
            sx * (opp_x - self_x) * px,
            (opp_y - self_y) * fy * py,
            sx * opp_vx * VS,
            opp_vy * fy * VS,
        ],
        dtype=np.float64,
    )
