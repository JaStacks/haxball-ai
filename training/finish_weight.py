"""Finish reward — shoot when the goal mouth is open and the ball is in range."""

from __future__ import annotations

import numpy as np

from training.attack_weight import BALL_CONTROL_DIST, has_possession, opponent_goal_x
from training.defend_weight import angle_coverage_fraction, between_ball_and_goal

SHOOT_RANGE = 300.0
BLOCK_OPEN = 0.18
GOAL_HALF_WIDTH = 85.0


def opponent_behind_ball(ball: np.ndarray, opp: np.ndarray, *, attacking_red: bool) -> bool:
    margin = 45.0
    if attacking_red:
        return float(opp[0]) < float(ball[0]) - margin
    return float(opp[0]) > float(ball[0]) + margin


def is_goal_open(
    ball: np.ndarray,
    opp: np.ndarray,
    goal_x: float,
    *,
    attacking_red: bool,
) -> bool:
    ogx = opponent_goal_x(goal_x, attacking_red)
    goal_center = np.array([ogx, 0.0])

    if opponent_behind_ball(ball, opp, attacking_red=attacking_red):
        return True
    if not between_ball_and_goal(ball, opp, goal_center):
        return True

    block_frac = angle_coverage_fraction(
        ball,
        opp,
        goal_x,
        defending_red=not attacking_red,
    )
    return block_frac < BLOCK_OPEN


def finish_score(
    ball: np.ndarray,
    player: np.ndarray,
    opp: np.ndarray,
    goal_x: float,
    *,
    attacking_red: bool,
) -> float:
    """
    0..1 reward for being in a scoring position with an open lane.
    Encourages taking shots when the keeper is beaten or out of position.
    """
    if not has_possession(ball, player):
        return 0.0

    ogx = opponent_goal_x(goal_x, attacking_red)
    goal_dist = float(np.hypot(ball[0] - ogx, ball[1]))
    if goal_dist > SHOOT_RANGE:
        return 0.0

    open_goal = is_goal_open(ball, opp, goal_x, attacking_red=attacking_red)
    proximity = 1.0 - min(1.0, goal_dist / SHOOT_RANGE)
    centered = 1.0 - min(1.0, abs(float(ball[1])) / (GOAL_HALF_WIDTH + 20.0))

    if not open_goal:
        if goal_dist > 130.0 or abs(float(ball[1])) > GOAL_HALF_WIDTH:
            return 0.0
        return 0.35 * proximity * centered

    return proximity * (0.5 + 0.5 * centered)


def finish_reward(
    ball: np.ndarray,
    player: np.ndarray,
    opp: np.ndarray,
    goal_x: float,
    *,
    attacking_red: bool,
) -> float:
    return finish_score(ball, player, opp, goal_x, attacking_red=attacking_red)


def kick_finish_score(
    ball: np.ndarray,
    player: np.ndarray,
    opp: np.ndarray,
    goal_x: float,
    *,
    attacking_red: bool,
    kicked: bool,
) -> float:
    """
    Bonus when the learner kicks on an open goal (or tap-in) in shooting range.
    Teaches kick timing, not just dribbling into position.
    """
    if not kicked or not has_possession(ball, player):
        return 0.0

    ogx = opponent_goal_x(goal_x, attacking_red)
    goal_dist = float(np.hypot(ball[0] - ogx, ball[1]))
    if goal_dist > SHOOT_RANGE:
        return 0.0

    open_goal = is_goal_open(ball, opp, goal_x, attacking_red=attacking_red)
    centered = abs(float(ball[1])) <= GOAL_HALF_WIDTH + 15.0
    tap_in = goal_dist < 130.0

    if not open_goal and not (centered and tap_in):
        return 0.0

    proximity = 1.0 - min(1.0, goal_dist / SHOOT_RANGE)
    centering = 1.0 - min(1.0, abs(float(ball[1])) / (GOAL_HALF_WIDTH + 20.0))
    return proximity * (0.55 + 0.45 * centering)


def kick_finish_reward(
    ball: np.ndarray,
    player: np.ndarray,
    opp: np.ndarray,
    goal_x: float,
    *,
    attacking_red: bool,
    kicked: bool,
) -> float:
    return kick_finish_score(ball, player, opp, goal_x, attacking_red=attacking_red, kicked=kicked)


def finish_rewards_batch(
    ball_pos: np.ndarray,
    learner_pos: np.ndarray,
    opp_pos: np.ndarray,
    attacking_red: np.ndarray,
    goal_x: float,
) -> np.ndarray:
    n = ball_pos.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        out[i] = finish_reward(
            ball_pos[i],
            learner_pos[i],
            opp_pos[i],
            goal_x,
            attacking_red=bool(attacking_red[i]),
        )
    return out


def kick_finish_rewards_batch(
    ball_pos: np.ndarray,
    learner_pos: np.ndarray,
    opp_pos: np.ndarray,
    attacking_red: np.ndarray,
    goal_x: float,
    kick: np.ndarray,
) -> np.ndarray:
    n = ball_pos.shape[0]
    out = np.zeros(n, dtype=np.float64)
    for i in range(n):
        out[i] = kick_finish_reward(
            ball_pos[i],
            learner_pos[i],
            opp_pos[i],
            goal_x,
            attacking_red=bool(attacking_red[i]),
            kicked=bool(kick[i]),
        )
    return out
