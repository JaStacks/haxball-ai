"""Defensive positioning weights — angle coverage from ball to own goal."""

from __future__ import annotations

import numpy as np

RED = 1
BLUE = 2
GOAL_HALF_WIDTH = 85.0
PLAYER_RADIUS = 15.0
THREAT_X = 120.0


def decode_positions_from_obs(
    obs: np.ndarray,
    team: int,
    px: float,
    py: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode (self_xy, ball_xy) from a DefaultObs row. team: 1=red, 2=blue."""
    obs = np.asarray(obs, dtype=np.float64)
    sx = 1.0 if team == RED else -1.0
    self_x = sx * obs[0] / px
    self_y = obs[1] / py
    ball_x = self_x + sx * obs[4] / px
    ball_y = self_y + obs[5] / py
    return np.array([self_x, self_y]), np.array([ball_x, ball_y])


def own_goal_x(goal_x: float, defending_red: bool) -> float:
    return -goal_x if defending_red else goal_x


def is_threatened(ball_x: float, *, defending_red: bool, threat_x: float = THREAT_X) -> bool:
    """Ball is in the attacking third threatening our goal (matches goalie_action)."""
    if defending_red:
        return ball_x < threat_x
    return ball_x > -threat_x


def between_ball_and_goal(ball: np.ndarray, player: np.ndarray, goal: np.ndarray) -> bool:
    """Player sits on the segment from ball toward goal mouth (not behind either)."""
    g = goal - ball
    g_len_sq = float(np.dot(g, g))
    if g_len_sq < 1e-6:
        return False
    t = float(np.dot(player - ball, g) / g_len_sq)
    return 0.04 < t < 0.96


def _relative_angle(ball: np.ndarray, target: np.ndarray, center_angle: float) -> float:
    a = float(np.arctan2(target[1] - ball[1], target[0] - ball[0]))
    d = a - center_angle
    return float(((d + np.pi) % (2 * np.pi)) - np.pi)


def angle_coverage_fraction(
    ball: np.ndarray,
    player: np.ndarray,
    goal_x: float,
    *,
    defending_red: bool,
    goal_half_width: float = GOAL_HALF_WIDTH,
    player_radius: float = PLAYER_RADIUS,
) -> float:
    """
    Fraction of the goal mouth angular width (from the ball) blocked by the player disc.
    Returns 0..1.
    """
    gx = own_goal_x(goal_x, defending_red)
    goal_top = np.array([gx, goal_half_width])
    goal_bot = np.array([gx, -goal_half_width])
    center_angle = float(np.arctan2(-ball[1], gx - ball[0]))

    a_top = _relative_angle(ball, goal_top, center_angle)
    a_bot = _relative_angle(ball, goal_bot, center_angle)
    g_lo, g_hi = (a_bot, a_top) if a_bot < a_top else (a_top, a_bot)
    g_span = g_hi - g_lo
    if g_span < 1e-6:
        return 0.0

    dist_bp = float(np.linalg.norm(player - ball))
    if dist_bp < 1e-6:
        return 0.0

    ang_radius = float(np.arctan2(player_radius, dist_bp))
    a_player = _relative_angle(ball, player, center_angle)
    p_lo, p_hi = a_player - ang_radius, a_player + ang_radius

    overlap = max(0.0, min(g_hi, p_hi) - max(g_lo, p_lo))
    return float(np.clip(overlap / g_span, 0.0, 1.0))


def defend_coverage_score(
    ball: np.ndarray,
    player: np.ndarray,
    goal_x: float,
    *,
    defending_red: bool,
    goal_half_width: float = GOAL_HALF_WIDTH,
    player_radius: float = PLAYER_RADIUS,
) -> float:
    """0..1 score combining angular coverage with on-line positioning."""
    gx = own_goal_x(goal_x, defending_red)
    goal_center = np.array([gx, 0.0])
    coverage = angle_coverage_fraction(
        ball,
        player,
        goal_x,
        defending_red=defending_red,
        goal_half_width=goal_half_width,
        player_radius=player_radius,
    )
    if not between_ball_and_goal(ball, player, goal_center):
        coverage *= 0.25
    return coverage


def tick_defend_weight(
    obs: np.ndarray,
    team: int,
    goal_x: float,
    px: float,
    py: float,
    *,
    defend_bonus: float = 0.75,
    goal_half_width: float = GOAL_HALF_WIDTH,
) -> float:
    """
    Per-tick BC sample-weight multiplier.
    Neutral (1.0) when not threatened; up to 1+defend_bonus when covering the shot angle.
    """
    self_xy, ball_xy = decode_positions_from_obs(obs, team, px, py)
    defending_red = team == RED
    if not is_threatened(float(ball_xy[0]), defending_red=defending_red):
        return 1.0
    score = defend_coverage_score(
        ball_xy,
        self_xy,
        goal_x,
        defending_red=defending_red,
        goal_half_width=goal_half_width,
    )
    return 1.0 + defend_bonus * score


def defend_reward(
    ball: np.ndarray,
    player: np.ndarray,
    goal_x: float,
    *,
    defending_red: bool,
    goal_half_width: float = GOAL_HALF_WIDTH,
) -> float:
    """Dense PPO reward term when the ball threatens our goal."""
    if not is_threatened(float(ball[0]), defending_red=defending_red):
        return 0.0
    return defend_coverage_score(
        ball,
        player,
        goal_x,
        defending_red=defending_red,
        goal_half_width=goal_half_width,
    )


def defend_rewards_batch(
    ball_pos: np.ndarray,
    learner_pos: np.ndarray,
    defending_red: np.ndarray,
    goal_x: float,
    *,
    goal_half_width: float = GOAL_HALF_WIDTH,
) -> np.ndarray:
    """Dense defending reward per env, shape (n_envs,)."""
    n = ball_pos.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        out[i] = defend_reward(
            ball_pos[i],
            learner_pos[i],
            goal_x,
            defending_red=bool(defending_red[i]),
            goal_half_width=goal_half_width,
        )
    return out
