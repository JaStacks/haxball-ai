"""Combined shaped reward for live tick scoring."""

from __future__ import annotations

import numpy as np

from training.attack_weight import attack_reward
from training.defend_weight import RED, defend_reward
from training.territory_weight import territory_reward

DEFEND_W = 0.4
ATTACK_W = 0.35
TERRITORY_W = 0.25


def shaped_tick_rewards(
    ball: np.ndarray,
    player: np.ndarray,
    goal_x: float,
    bot_team: int,
    *,
    prev_ball_x: float | None = None,
) -> dict[str, float]:
    attacking_red = bot_team == RED
    defend = defend_reward(ball, player, goal_x, defending_red=attacking_red)
    attack = attack_reward(ball, player, goal_x, attacking_red=attacking_red)
    territory = territory_reward(float(ball[0]), bot_team=bot_team, prev_ball_x=prev_ball_x)
    total = DEFEND_W * defend + ATTACK_W * attack + TERRITORY_W * territory
    return {
        "defend": float(defend),
        "attack": float(attack),
        "territory": float(territory),
        "total": float(total),
    }
