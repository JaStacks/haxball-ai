"""Approach / touch rewards — chase the ball and kick when close (no idle freeze)."""

from __future__ import annotations

import numpy as np

FAR_DIST = 45.0
NEAR_DIST = 42.0
TOUCH_KICK_WEIGHT = 1.0


def approach_rewards_batch(
    ball_pos: np.ndarray,
    learner_pos: np.ndarray,
    bins: np.ndarray,
    attacking_red: np.ndarray,
    prev_learner_pos: np.ndarray | None = None,
) -> np.ndarray:
    """
    Reward policy-frame movement toward the ball when far, closing distance, and kicking when near.

    `bins` are (n, 3) policy bins (dx,dy in {0,1,2}, kick in {0,1,...}).
    `attacking_red` is True when the learner is red (policy x == world x).
    """
    d = ball_pos - learner_pos
    dist = np.hypot(d[:, 0], d[:, 1])
    wx = np.sign(d[:, 0])
    wy = np.sign(d[:, 1])
    sx = np.where(attacking_red, 1.0, -1.0)
    want_x = sx * wx
    want_y = wy

    ax = bins[:, 0].astype(np.float64) - 1.0
    ay = bins[:, 1].astype(np.float64) - 1.0
    kick = bins[:, 2].astype(np.float64) > 0

    agree_x = (np.abs(wx) < 1e-9) | (ax == want_x)
    agree_y = (np.abs(wy) < 1e-9) | (ay == want_y)
    far = dist > FAR_DIST
    scale = np.clip(dist / 200.0, 0.3, 1.0)
    approach = far * (0.55 * agree_x + 0.45 * agree_y) * scale

    # Potential: actually got closer to the ball since last decision.
    close_bonus = np.zeros_like(dist)
    if prev_learner_pos is not None:
        prev_dist = np.hypot(ball_pos[:, 0] - prev_learner_pos[:, 0], ball_pos[:, 1] - prev_learner_pos[:, 1])
        closed = (prev_dist - dist) / 35.0
        close_bonus = far * np.clip(closed, 0.0, 1.0)

    near = dist < NEAR_DIST
    touch_kick = near * kick
    # Small bonus for being on the ball (even before kick) so chase doesn't die at contact.
    on_ball = (dist < 28.0).astype(np.float64) * 0.25

    return (
        approach.astype(np.float64)
        + 0.5 * close_bonus.astype(np.float64)
        + TOUCH_KICK_WEIGHT * touch_kick.astype(np.float64)
        + on_ball
    )


def freeze_penalties_batch(
    ball_pos: np.ndarray,
    learner_pos: np.ndarray,
    bins: np.ndarray,
    *,
    far_dist: float = 70.0,
    near_dist: float = 45.0,
) -> np.ndarray:
    """1 when idling far from ball, or freezing next to ball without kicking."""
    d = ball_pos - learner_pos
    dist = np.hypot(d[:, 0], d[:, 1])
    idle = (bins[:, 0] == 1) & (bins[:, 1] == 1)
    no_kick = bins[:, 2] == 0
    far_idle = idle & (dist > far_dist)
    near_freeze = idle & no_kick & (dist < near_dist)
    return (far_idle | near_freeze).astype(np.float64)
