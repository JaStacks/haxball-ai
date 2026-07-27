"""Ball-progress reward — move the ball toward the opponent goal."""

from __future__ import annotations

import numpy as np

from training.attack_weight import has_possession, opponent_goal_x


def ball_progress_score(
    ball: np.ndarray,
    prev_ball: np.ndarray,
    player: np.ndarray,
    goal_x: float,
    *,
    attacking_red: bool,
) -> float:
    """
    Potential-based shaping: reward reducing distance from ball to opponent goal.
    Stronger when the learner has (or nearly has) possession so it credits carries/shots.
    """
    ogx = opponent_goal_x(goal_x, attacking_red)
    prev_dist = float(np.hypot(prev_ball[0] - ogx, prev_ball[1]))
    curr_dist = float(np.hypot(ball[0] - ogx, ball[1]))
    # ~1.0 for closing ~40 units in one decision window
    delta = (prev_dist - curr_dist) / 40.0
    progress = float(np.clip(delta, -1.0, 1.0))
    if progress <= 0.0:
        return progress * 0.25  # mild penalty for giving ground

    near = has_possession(ball, player, max_dist=55.0)
    weight = 1.0 if near else 0.35
    return weight * progress


def ball_progress_rewards_batch(
    ball_pos: np.ndarray,
    prev_ball_pos: np.ndarray,
    learner_pos: np.ndarray,
    attacking_red: np.ndarray,
    goal_x: float,
) -> np.ndarray:
    n = ball_pos.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        out[i] = ball_progress_score(
            ball_pos[i],
            prev_ball_pos[i],
            learner_pos[i],
            goal_x,
            attacking_red=bool(attacking_red[i]),
        )
    return out
