"""Tests for ball-progress reward shaping."""

from __future__ import annotations

import numpy as np

from training.ball_progress_weight import ball_progress_rewards_batch, ball_progress_score


def test_ball_progress_rewards_closing_with_possession():
    ball = np.array([100.0, 0.0])
    prev = np.array([50.0, 0.0])
    player = np.array([95.0, 0.0])
    # red attacks +x; ball moved toward goal at +370
    score = ball_progress_score(ball, prev, player, 370.0, attacking_red=True)
    assert score > 0.5


def test_ball_progress_batch_blue():
    # blue attacks -x; ball from 0 -> -80 is progress
    ball = np.array([[-80.0, 0.0]])
    prev = np.array([[0.0, 0.0]])
    player = np.array([[-70.0, 0.0]])
    out = ball_progress_rewards_batch(ball, prev, player, np.array([False]), 370.0)
    assert out[0] > 0.3
