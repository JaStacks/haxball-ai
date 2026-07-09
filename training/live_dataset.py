"""Load live match JSONL recordings for offline fine-tuning."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from training.attack_weight import tick_attack_weight
from training.defend_weight import tick_defend_weight

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RECORDINGS_DIR = ROOT / "recordings"


@dataclass
class ObsParams:
    bot_team: int = 2
    goal_x: float = 370.0
    px: float = 1 / 420
    py: float = 1 / 200
    goal_half_width: float = 85.0
    defend_bonus: float = 0.75
    attack_bonus: float = 0.5


@dataclass
class LiveEpisode:
    episode_id: int
    obs: np.ndarray  # (T, obs_dim)
    bins: np.ndarray  # (T, 3) int64
    bot_goals: int
    opp_goals: int
    weight: float
    bot_team: int = 2
    reward_totals: np.ndarray | None = None  # (T,) when recorded with shaped rewards


def _episode_weight(bot_goals: int, opp_goals: int, min_weight: float = 0.0) -> float:
    """Upweight wins; skip or heavily downweight losses."""
    margin = bot_goals - opp_goals
    if margin > 0:
        return 1.0 + 0.5 * margin
    if margin < 0:
        return max(min_weight, 1.0 + 0.15 * margin)
    return 1.0


def load_recordings(
    recordings_dir: Path | None = None,
    *,
    min_ticks: int = 8,
    wins_only: bool = True,
) -> list[LiveEpisode]:
    base = recordings_dir or DEFAULT_RECORDINGS_DIR
    if not base.exists():
        return []

    episodes: dict[int, dict] = {}
    bot_team = 2
    # Each game_start gets a unique id — raw "episode" repeats across files (usually 1).
    next_eid = 0
    eid_map: dict[tuple[str, int], int] = {}

    for path in sorted(base.glob("*.jsonl")):
        path_key = path.name
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            kind = row.get("type")

            if kind == "session_start":
                bot_team = int(row.get("bot_team", 2))
            elif kind == "game_start":
                raw = int(row["episode"])
                next_eid += 1
                eid_map[(path_key, raw)] = next_eid
                episodes[next_eid] = {
                    "obs": [],
                    "bins": [],
                    "reward_totals": [],
                    "bot_goals": 0,
                    "opp_goals": 0,
                    "bot_team": bot_team,
                    "source": path_key,
                }
            elif kind == "tick":
                raw = int(row["episode"])
                eid = eid_map.get((path_key, raw))
                if eid is None or eid not in episodes:
                    continue
                episodes[eid]["obs"].append(row["obs"])
                episodes[eid]["bins"].append(row["bins"])
                rewards = row.get("rewards") or {}
                episodes[eid]["reward_totals"].append(float(rewards.get("total", 0.0)))
            elif kind == "game_stop":
                raw = int(row["episode"])
                eid = eid_map.get((path_key, raw))
                if eid is None or eid not in episodes:
                    continue
                episodes[eid]["bot_goals"] = int(row.get("bot_goals", 0))
                episodes[eid]["opp_goals"] = int(row.get("opp_goals", 0))

    out: list[LiveEpisode] = []
    for eid, data in sorted(episodes.items()):
        if len(data["obs"]) < min_ticks:
            continue
        bg, og = data["bot_goals"], data["opp_goals"]
        if wins_only and bg <= og:
            continue
        rt = data["reward_totals"]
        reward_arr = np.asarray(rt, dtype=np.float32) if any(r > 0 for r in rt) else None
        out.append(
            LiveEpisode(
                episode_id=eid,
                obs=np.asarray(data["obs"], dtype=np.float32),
                bins=np.asarray(data["bins"], dtype=np.int64),
                bot_goals=bg,
                opp_goals=og,
                weight=_episode_weight(bg, og),
                bot_team=int(data.get("bot_team", 2)),
                reward_totals=reward_arr,
            )
        )
    return out


def summarize_recordings(recordings_dir: Path | None = None, *, min_ticks: int = 8) -> dict:
    """Count completed games and outcomes in JSONL recordings."""
    episodes = load_recordings(recordings_dir, min_ticks=min_ticks, wins_only=False)
    wins = sum(1 for ep in episodes if ep.bot_goals > ep.opp_goals)
    losses = sum(1 for ep in episodes if ep.bot_goals < ep.opp_goals)
    ties = len(episodes) - wins - losses
    return {
        "games": len(episodes),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "ticks": sum(len(ep.obs) for ep in episodes),
    }


def _segment_windows(length: int, center: int, half: int) -> tuple[int, int]:
    start = max(0, center - half)
    end = min(length, center + half + 1)
    return start, end


def sample_shaped_ticks(
    episodes: list[LiveEpisode],
    *,
    top_pct: float = 0.3,
    min_reward: float = 0.0,
    segment_half: int = 8,
    max_segments_per_episode: int = 5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample high-reward contiguous segments across all games (no wins-only)."""
    if not episodes:
        raise ValueError("No live episodes found")

    obs_parts: list[np.ndarray] = []
    bin_parts: list[np.ndarray] = []
    weight_parts: list[np.ndarray] = []

    for ep in episodes:
        n = len(ep.obs)
        if ep.reward_totals is not None and ep.reward_totals.size == n:
            scores = ep.reward_totals
        else:
            scores = np.zeros(n, dtype=np.float32)

        if min_reward > 0:
            candidates = np.where(scores >= min_reward)[0]
        else:
            k = max(1, int(np.ceil(n * top_pct)))
            order = np.argsort(scores)
            candidates = order[-k:]

        if candidates.size == 0:
            continue

        peak_order = candidates[np.argsort(scores[candidates])[::-1]]
        used: set[int] = set()
        segments = 0
        for peak in peak_order:
            if segments >= max_segments_per_episode:
                break
            if peak in used:
                continue
            start, end = _segment_windows(n, int(peak), segment_half)
            if any(i in used for i in range(start, end)):
                continue
            for i in range(start, end):
                used.add(i)
            seg_scores = scores[start:end]
            # Floor tiny rewards so zero-reward peaks don't collapse weights to ~0.
            w = np.maximum(seg_scores, 0.05) ** 2
            obs_parts.append(ep.obs[start:end])
            bin_parts.append(ep.bins[start:end])
            weight_parts.append(w.astype(np.float32))
            segments += 1

    if not obs_parts:
        raise ValueError("No shaped ticks matched filters — record with rewards or lower thresholds")

    return (
        np.concatenate(obs_parts, axis=0),
        np.concatenate(bin_parts, axis=0),
        np.concatenate(weight_parts, axis=0),
    )


def stack_episodes(
    episodes: list[LiveEpisode],
    obs_params: ObsParams | None = None,
    *,
    shaped: bool = False,
    reward_top_pct: float = 0.3,
    min_reward: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten episodes to (obs, bins, sample_weights)."""
    if not episodes:
        raise ValueError("No live episodes found — play with RECORD_LIVE=1 first")

    if shaped:
        return sample_shaped_ticks(
            episodes,
            top_pct=reward_top_pct,
            min_reward=min_reward,
        )

    params = obs_params or ObsParams()
    obs_parts, bin_parts, weights = [], [], []
    for ep in episodes:
        n = len(ep.obs)
        obs_parts.append(ep.obs)
        bin_parts.append(ep.bins)
        team = ep.bot_team if ep.bot_team else params.bot_team
        tick_w = np.array(
            [
                ep.weight
                * tick_defend_weight(
                    ep.obs[i],
                    team,
                    params.goal_x,
                    params.px,
                    params.py,
                    defend_bonus=params.defend_bonus,
                    goal_half_width=params.goal_half_width,
                )
                * tick_attack_weight(
                    ep.obs[i],
                    team,
                    params.goal_x,
                    params.px,
                    params.py,
                    attack_bonus=params.attack_bonus,
                )
                for i in range(n)
            ],
            dtype=np.float32,
        )
        weights.append(tick_w)

    return (
        np.concatenate(obs_parts, axis=0),
        np.concatenate(bin_parts, axis=0),
        np.concatenate(weights, axis=0),
    )
