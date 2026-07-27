"""Tests for approach / freeze reward shaping."""

from __future__ import annotations

import numpy as np

from training.approach_weight import approach_rewards_batch, freeze_penalties_batch


def test_approach_rewards_toward_ball_both_sides():
    ball = np.array([[0.0, 0.0], [0.0, 0.0]])
    # red at -200 (needs +x world / +x policy), blue at +200 (needs -x world / +x policy)
    players = np.array([[-200.0, 0.0], [200.0, 0.0]])
    bins = np.array([[2, 1, 0], [2, 1, 0]], dtype=np.int64)
    attacking_red = np.array([True, False])
    rew = approach_rewards_batch(ball, players, bins, attacking_red)
    assert rew[0] > 0.2
    assert rew[1] > 0.2


def test_approach_rewards_kick_near_ball():
    ball = np.array([[0.0, 0.0]])
    players = np.array([[20.0, 0.0]])
    bins_kick = np.array([[1, 1, 1]], dtype=np.int64)
    bins_idle = np.array([[1, 1, 0]], dtype=np.int64)
    ar = np.array([True])
    assert approach_rewards_batch(ball, players, bins_kick, ar)[0] > 0.9
    # idle near ball still gets small on_ball bonus
    assert 0.0 < approach_rewards_batch(ball, players, bins_idle, ar)[0] < 0.4


def test_freeze_penalties_near_and_far():
    ball = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    players = np.array([[200.0, 0.0], [20.0, 0.0], [20.0, 0.0]])
    bins = np.array([[1, 1, 0], [1, 1, 0], [2, 1, 1]], dtype=np.int64)
    pen = freeze_penalties_batch(ball, players, bins)
    assert pen[0] == 1.0  # far idle
    assert pen[1] == 1.0  # near freeze
    assert pen[2] == 0.0  # moving + kick
