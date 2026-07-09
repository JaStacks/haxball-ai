"""Tests for scripted training opponents."""

from __future__ import annotations

import numpy as np

from haxballgym import make_default_env

from training.ppo_self_play import (
    chase_action,
    goalie_action,
    idle_action,
    sample_scripted_opponents,
)


def test_scripted_action_shapes():
    env = make_default_env(8, 1, 1)
    env.reset()
    state = env.prev_state
    chase = chase_action(state, 8)
    goalie = goalie_action(state, 8, goal_x=370.0)
    idle = idle_action(state, 8)
    assert chase.shape == (8, 2, 3)
    assert goalie.shape == (8, 2, 3)
    assert idle.shape == (8, 2, 3)
    assert chase.dtype == np.int64
    assert goalie.dtype == np.int64
    assert idle.dtype == np.int64
    assert np.all(idle[..., 0] == 1) and np.all(idle[..., 1] == 1) and np.all(idle[..., 2] == 0)


def test_opponent_mix_partitions():
    rng = np.random.default_rng(0)
    chase, goalie, idle = sample_scripted_opponents(rng, 10_000, 0.3, 0.4, 0.2)
    assert not np.any(chase & goalie)
    assert not np.any(chase & idle)
    assert not np.any(goalie & idle)
    assert abs(chase.mean() - 0.3) < 0.02
    assert abs(goalie.mean() - 0.4) < 0.02
    assert abs(idle.mean() - 0.2) < 0.02
    assert abs((~chase & ~goalie & ~idle).mean() - 0.1) < 0.02
