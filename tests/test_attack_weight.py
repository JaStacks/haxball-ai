"""Tests for attack scoring weights."""

from __future__ import annotations

import numpy as np

from training.attack_weight import attack_score, has_possession, tick_attack_weight
from inference.obs_builder import build_obs_js_compatible


def test_has_possession_near_ball():
    ball = np.array([0.0, 0.0])
    player = np.array([20.0, 0.0])
    assert has_possession(ball, player)


def test_attack_score_higher_near_goal():
    goal_x = 370.0
    ball_far = np.array([100.0, 0.0])
    ball_near = np.array([300.0, 10.0])
    player_far = ball_far + np.array([5.0, 0.0])
    player_near = ball_near + np.array([5.0, 0.0])
    far = attack_score(ball_far, player_far, goal_x, attacking_red=True)
    near = attack_score(ball_near, player_near, goal_x, attacking_red=True)
    assert near > far > 0


def test_tick_attack_weight_neutral_without_possession():
    obs = build_obs_js_compatible(
        0.0, 0.0, 0.0, 0.0, 200.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, team=1
    )
    w = tick_attack_weight(obs, team=1, goal_x=370.0, px=1 / 420, py=1 / 200)
    assert w == 1.0
