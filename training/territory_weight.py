"""Territory reward — ball in opponent half."""

from __future__ import annotations

import numpy as np

RED = 1


def in_opponent_half(ball_x: float, *, attacking_red: bool) -> bool:
    if attacking_red:
        return ball_x > 0.0
    return ball_x < 0.0


def territory_score(
    ball_x: float,
    *,
    attacking_red: bool,
    prev_ball_x: float | None = None,
) -> float:
    """0..1 when ball is in opponent half; bonus on crossing midfield."""
    in_opp = in_opponent_half(ball_x, attacking_red=attacking_red)
    score = 1.0 if in_opp else 0.0
    if prev_ball_x is not None and in_opp and not in_opponent_half(prev_ball_x, attacking_red=attacking_red):
        score = min(1.0, score + 0.5)
    return score


def territory_reward(
    ball_x: float,
    *,
    bot_team: int,
    prev_ball_x: float | None = None,
) -> float:
    return territory_score(ball_x, attacking_red=bot_team == RED, prev_ball_x=prev_ball_x)


def territory_rewards_batch(
    ball_pos: np.ndarray,
    attacking_red: np.ndarray,
) -> np.ndarray:
    n = ball_pos.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        out[i] = territory_score(float(ball_pos[i, 0]), attacking_red=bool(attacking_red[i]))
    return out
