"""Attacking / scoring reward — ball toward opponent goal with possession."""

from __future__ import annotations

import numpy as np

RED = 1
BALL_CONTROL_DIST = 35.0
ATTACK_X = 80.0


def opponent_goal_x(goal_x: float, attacking_red: bool) -> float:
    return goal_x if attacking_red else -goal_x


def has_possession(ball: np.ndarray, player: np.ndarray, max_dist: float = BALL_CONTROL_DIST) -> bool:
    return float(np.linalg.norm(ball - player)) < max_dist


def in_attacking_third(ball_x: float, *, attacking_red: bool, attack_x: float = ATTACK_X) -> bool:
    if attacking_red:
        return ball_x > -attack_x
    return ball_x < attack_x


def attack_score(
    ball: np.ndarray,
    player: np.ndarray,
    goal_x: float,
    *,
    attacking_red: bool,
) -> float:
    """
    0..1 reward shaping for pushing the ball toward the opponent goal.
    Active only with possession in the attacking half.
    """
    if not has_possession(ball, player):
        return 0.0
    if not in_attacking_third(float(ball[0]), attacking_red=attacking_red):
        return 0.0

    ogx = opponent_goal_x(goal_x, attacking_red)
    goal_dist = float(np.hypot(ball[0] - ogx, ball[1]))
    # Closer to mouth = higher; classic pitch ~740 units red goal to blue goal.
    proximity = 1.0 - min(1.0, goal_dist / (2.0 * goal_x))

    # Prefer centered approach — easier finish.
    centering = 1.0 - min(1.0, abs(float(ball[1])) / 160.0)

    # Player between ball and goal (driving forward, not dribbling backward).
    g = np.array([ogx, 0.0]) - ball
    g_len_sq = float(np.dot(g, g))
    forward = 0.5
    if g_len_sq > 1e-6:
        t = float(np.dot(player - ball, g) / g_len_sq)
        forward = float(np.clip(t, 0.0, 1.0))

    return proximity * (0.55 + 0.25 * centering + 0.2 * forward)


def attack_reward(
    ball: np.ndarray,
    player: np.ndarray,
    goal_x: float,
    *,
    attacking_red: bool,
) -> float:
    return attack_score(ball, player, goal_x, attacking_red=attacking_red)


def attack_rewards_batch(
    ball_pos: np.ndarray,
    learner_pos: np.ndarray,
    attacking_red: np.ndarray,
    goal_x: float,
) -> np.ndarray:
    n = ball_pos.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        out[i] = attack_reward(
            ball_pos[i],
            learner_pos[i],
            goal_x,
            attacking_red=bool(attacking_red[i]),
        )
    return out


def tick_attack_weight(
    obs: np.ndarray,
    team: int,
    goal_x: float,
    px: float,
    py: float,
    *,
    attack_bonus: float = 0.5,
) -> float:
    """BC sample-weight multiplier when possessing in attack (for live fine-tune)."""
    from training.defend_weight import decode_positions_from_obs

    self_xy, ball_xy = decode_positions_from_obs(obs, team, px, py)
    score = attack_score(ball_xy, self_xy, goal_x, attacking_red=team == RED)
    if score <= 0:
        return 1.0
    return 1.0 + attack_bonus * score
