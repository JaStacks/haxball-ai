"""Tests for shaped live tick sampling."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from training.live_dataset import load_recordings, sample_shaped_ticks, stack_episodes


def _write_shaped_jsonl(tmp_path: Path) -> None:
    lines = [
        {"type": "session_start", "bot_team": 2},
        {"type": "game_start", "episode": 1},
    ]
    for i in range(20):
        total = 0.1 if i < 15 else 0.8
        lines.append(
            {
                "type": "tick",
                "episode": 1,
                "tick_id": i,
                "obs": [0.0] * 16,
                "bins": [1, 1, 0],
                "rewards": {"defend": 0, "attack": 0, "territory": total, "total": total},
            }
        )
    lines.append(
        {
            "type": "game_stop",
            "episode": 1,
            "bot_goals": 0,
            "opp_goals": 3,
            "scores": {"red": 3, "blue": 0},
        }
    )
    (tmp_path / "live_test.jsonl").write_text(
        "\n".join(json.dumps(x) for x in lines),
        encoding="utf-8",
    )


def test_load_recordings_includes_losses_when_not_wins_only(tmp_path: Path):
    _write_shaped_jsonl(tmp_path)
    eps = load_recordings(tmp_path, min_ticks=8, wins_only=False)
    assert len(eps) == 1
    assert eps[0].reward_totals is not None
    assert eps[0].reward_totals.shape[0] == 20


def test_sample_shaped_ticks_from_loss_game(tmp_path: Path):
    _write_shaped_jsonl(tmp_path)
    eps = load_recordings(tmp_path, min_ticks=8, wins_only=False)
    obs, bins, weights = sample_shaped_ticks(eps, top_pct=0.2, segment_half=4)
    assert obs.shape[0] > 0
    assert bins.shape == (obs.shape[0], 3)
    assert weights.min() > 0


def test_stack_episodes_shaped_mode(tmp_path: Path):
    _write_shaped_jsonl(tmp_path)
    eps = load_recordings(tmp_path, min_ticks=8, wins_only=False)
    obs, bins, weights = stack_episodes(eps, shaped=True, reward_top_pct=0.25)
    assert len(obs) > 0
    assert np.all(weights >= 0)
