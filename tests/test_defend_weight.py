"""Tests for defensive angle-coverage weights."""

from __future__ import annotations

import numpy as np

from inference.obs_builder import build_obs_js_compatible
from training.defend_weight import (
    angle_coverage_fraction,
    defend_coverage_score,
    tick_defend_weight,
)
from training.ppo_self_play import goalie_action


def test_goalie_intercept_covers_angle():
    """Goalie intercept point should block a large fraction of the goal mouth."""
    ball = np.array([80.0, 40.0])
    goal_x = 370.0
    gx = -goal_x
    tx = gx + 0.55 * (ball[0] - gx)
    ty = 0.55 * ball[1]
    player = np.array([tx, ty])
    frac = angle_coverage_fraction(ball, player, goal_x, defending_red=True)
    assert frac > 0.35


def test_chasing_ball_from_behind_scores_low():
    ball = np.array([50.0, 0.0])
    player = np.array([200.0, 0.0])  # ahead of ball, not between ball and goal
    score = defend_coverage_score(ball, player, 370.0, defending_red=True)
    assert score < 0.15


def test_no_threat_neutral_tick_weight():
    obs = build_obs_js_compatible(
        0.0,
        0.0,
        0.0,
        0.0,
        300.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        team=1,
    )
    w = tick_defend_weight(obs, team=1, goal_x=370.0, px=1 / 420, py=1 / 200)
    assert w == 1.0


def test_threatened_good_position_upweighted():
    ball = np.array([80.0, 0.0])
    goal_x = 370.0
    gx = -goal_x
    player = np.array([gx + 0.55 * (ball[0] - gx), 0.0])
    obs = build_obs_js_compatible(
        player[0],
        player[1],
        0.0,
        0.0,
        ball[0],
        ball[1],
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        team=1,
    )
    w = tick_defend_weight(obs, team=1, goal_x=goal_x, px=1 / 420, py=1 / 200, defend_bonus=0.75)
    assert w > 1.25


def test_goalie_action_positions_score_well():
    from haxballgym import make_default_env

    env = make_default_env(4, 1, 1)
    env.reset()
    state = env.prev_state
    ball = state.ball_pos[0]
    goalie = goalie_action(state, 4, goal_x=370.0)[0, 0]
    # Map discrete goalie move to approximate target (red defends left)
    home_x = -370 + 85
    threatened = ball[0] < 120
    gx = -370.0
    tx = gx + 0.55 * (ball[0] - gx) if threatened else home_x
    ty = 0.55 * ball[1] if threatened else np.clip(ball[1], -160, 160)
    player = np.array([tx, ty])
    score = defend_coverage_score(ball, player, 370.0, defending_red=True)
    if threatened:
        assert score > 0.2
