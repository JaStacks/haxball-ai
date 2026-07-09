"""Tests for live recording dataset loader."""

from __future__ import annotations

import json
from pathlib import Path

from training.live_dataset import load_recordings, stack_episodes


def test_load_live_recordings(tmp_path: Path):
    sample = tmp_path / "live_test.jsonl"
    rows = [
        {"type": "session_start", "bot_team": 2},
        {"type": "game_start", "episode": 1},
        {"type": "tick", "episode": 1, "tick_id": 8, "obs": [0.0] * 16, "bins": [1, 2, 0]},
        {"type": "tick", "episode": 1, "tick_id": 16, "obs": [1.0] * 16, "bins": [2, 1, 1]},
        {"type": "game_stop", "episode": 1, "bot_goals": 3, "opp_goals": 1},
    ]
    sample.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    episodes = load_recordings(tmp_path, min_ticks=2)
    assert len(episodes) == 1
    assert episodes[0].bot_goals == 3
    assert episodes[0].weight > 1.0

    obs, bins, weights = stack_episodes(episodes)
    assert obs.shape == (2, 16)
    assert bins.shape == (2, 3)
    assert len(weights) == 2
    assert weights.min() >= 1.0


def test_wins_only_skips_losses(tmp_path: Path):
    sample = tmp_path / "live_loss.jsonl"
    rows = [
        {"type": "game_start", "episode": 1},
        {"type": "tick", "episode": 1, "tick_id": 8, "obs": [0.0] * 16, "bins": [1, 2, 0]},
        {"type": "tick", "episode": 1, "tick_id": 16, "obs": [1.0] * 16, "bins": [2, 1, 1]},
        {"type": "game_stop", "episode": 1, "bot_goals": 1, "opp_goals": 5},
    ]
    sample.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert load_recordings(tmp_path, min_ticks=2, wins_only=True) == []


def test_load_recordings_unique_across_files(tmp_path: Path):
    """Episode ids usually restart at 1 per file — must not overwrite each other."""
    for i, name in enumerate(("a.jsonl", "b.jsonl", "c.jsonl")):
        rows = [
            {"type": "session_start", "bot_team": 2},
            {"type": "game_start", "episode": 1},
            {"type": "tick", "episode": 1, "obs": [float(i)] * 16, "bins": [1, 1, 0], "rewards": {"total": 0.5}},
            {"type": "tick", "episode": 1, "obs": [float(i + 1)] * 16, "bins": [2, 1, 0], "rewards": {"total": 0.2}},
            {"type": "game_stop", "episode": 1, "bot_goals": 0, "opp_goals": 3},
        ]
        (tmp_path / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    episodes = load_recordings(tmp_path, min_ticks=2, wins_only=False)
    assert len(episodes) == 3
    assert all(ep.reward_totals is not None for ep in episodes)
    assert {float(ep.obs[0, 0]) for ep in episodes} == {0.0, 1.0, 2.0}
