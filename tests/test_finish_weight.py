"""Tests for finish and kick-on-open PPO rewards."""

from __future__ import annotations

import numpy as np

from training.finish_weight import (
    finish_score,
    is_goal_open,
    kick_finish_score,
    kick_finish_rewards_batch,
)


def test_kick_finish_zero_without_kick():
    ball = np.array([250.0, 5.0])
    player = np.array([248.0, 5.0])
    opp = np.array([50.0, 40.0])
    assert kick_finish_score(ball, player, opp, 370.0, attacking_red=True, kicked=False) == 0.0


def test_kick_finish_bonus_on_open_goal():
    ball = np.array([250.0, 5.0])
    player = np.array([248.0, 5.0])
    opp = np.array([50.0, 40.0])
    assert is_goal_open(ball, opp, 370.0, attacking_red=True)
    no_kick = kick_finish_score(ball, player, opp, 370.0, attacking_red=True, kicked=False)
    with_kick = kick_finish_score(ball, player, opp, 370.0, attacking_red=True, kicked=True)
    assert no_kick == 0.0
    assert with_kick > 0.4


def test_kick_finish_no_bonus_when_blocked():
    ball = np.array([200.0, 0.0])
    player = np.array([195.0, 0.0])
    opp = np.array([320.0, 0.0])
    assert not is_goal_open(ball, opp, 370.0, attacking_red=True)
    assert kick_finish_score(ball, player, opp, 370.0, attacking_red=True, kicked=True) == 0.0


def test_kick_finish_batch():
    ball = np.array([[250.0, 5.0], [200.0, 0.0]])
    player = np.array([[248.0, 5.0], [195.0, 0.0]])
    opp = np.array([[50.0, 40.0], [320.0, 0.0]])
    attacking = np.array([True, True])
    kick = np.array([1, 1])
    out = kick_finish_rewards_batch(ball, player, opp, attacking, 370.0, kick)
    assert out[0] > 0.4
    assert out[1] == 0.0


def test_finish_position_reward_without_kick_requirement():
    ball = np.array([250.0, 5.0])
    player = np.array([248.0, 5.0])
    opp = np.array([50.0, 40.0])
    pos = finish_score(ball, player, opp, 370.0, attacking_red=True)
    assert pos > 0.3
