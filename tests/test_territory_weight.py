"""Tests for territory reward."""

from __future__ import annotations

from training.territory_weight import in_opponent_half, territory_score


def test_in_opponent_half_red():
    assert in_opponent_half(50, attacking_red=True)
    assert not in_opponent_half(-10, attacking_red=True)


def test_territory_crossing_bonus():
    assert territory_score(-20, attacking_red=True, prev_ball_x=-40) == 0.0
    assert territory_score(10, attacking_red=True, prev_ball_x=-5) == 1.0
    assert territory_score(10, attacking_red=True, prev_ball_x=-20) == 1.0
