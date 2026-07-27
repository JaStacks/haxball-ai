"""PPO self-play trainer adapted from HaxballGym rl/train.py."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from training.approach_weight import approach_rewards_batch, freeze_penalties_batch
from training.attack_weight import attack_rewards_batch
from training.ball_progress_weight import ball_progress_rewards_batch
from training.defend_weight import defend_rewards_batch
from training.finish_weight import finish_rewards_batch, kick_finish_rewards_batch
from training.territory_weight import territory_rewards_batch
from haxballgym import make_default_env
from haxballgym.state import RED as ENGINE_RED

DEVICE = torch.device("cpu")


@dataclass
class TrainConfig:
    n_envs: int = 512
    t: int = 64
    tick_skip: int = 8
    gamma: float = 0.9817
    lam: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    n_minibatches: int = 8
    lr: float = 3e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad: float = 0.5
    pool_size: int = 40
    snapshot_every: int = 20
    eval_every: int = 10
    hidden: int = 256
    depth: int = 2
    kick_values: int = 2
    stadium: str = "classic"
    goal_x: float = 370.0
    chase_opponent_frac: float = 0.25
    goalie_opponent_frac: float = 0.15
    idle_opponent_frac: float = 0.20
    pool_opponent_frac: float = 0.40
    defend_reward_coef: float = 0.16
    attack_reward_coef: float = 0.24
    finish_reward_coef: float = 0.32
    kick_finish_reward_coef: float = 0.45
    territory_reward_coef: float = 0.16
    approach_reward_coef: float = 0.14
    ball_progress_reward_coef: float = 0.12
    stall_penalty_coef: float = 0.10
    # Evaluation / promotion metric. "mix" uses a weighted goalie+chase composite.
    eval_opponent: str = "mix"
    eval_mix_goalie_weight: float = 0.45
    eval_mix_chase_weight: float = 0.55
    # Average this many mix evals before promote/save (cuts one-shot fluke spikes).
    eval_mix_repeats: int = 2

    @classmethod
    def from_dict(cls, d: dict) -> TrainConfig:
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


class Policy(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 256, depth: int = 2, n_kick: int = 2):
        super().__init__()
        layers, d = [], obs_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        self.trunk = nn.Sequential(*layers)
        self.head_x = nn.Linear(hidden, 3)
        self.head_y = nn.Linear(hidden, 3)
        self.head_k = nn.Linear(hidden, n_kick)
        self.value = nn.Linear(hidden, 1)

    def forward(self, obs):
        h = self.trunk(obs)
        return self.head_x(h), self.head_y(h), self.head_k(h), self.value(h).squeeze(-1)

    def act(self, obs):
        lx, ly, lk, v = self(obs)
        dx, dy, dk = Categorical(logits=lx), Categorical(logits=ly), Categorical(logits=lk)
        bx, by, bk = dx.sample(), dy.sample(), dk.sample()
        logp = dx.log_prob(bx) + dy.log_prob(by) + dk.log_prob(bk)
        return torch.stack([bx, by, bk], -1), logp, v

    def evaluate(self, obs, bins):
        lx, ly, lk, v = self(obs)
        dx, dy, dk = Categorical(logits=lx), Categorical(logits=ly), Categorical(logits=lk)
        logp = dx.log_prob(bins[:, 0]) + dy.log_prob(bins[:, 1]) + dk.log_prob(bins[:, 2])
        ent = dx.entropy() + dy.entropy() + dk.entropy()
        return logp, ent, v


def _discrete_dir(delta: np.ndarray) -> np.ndarray:
    return np.sign(delta).astype(np.int64) + 1


def _policy_frame_delta(state, world_delta: np.ndarray) -> np.ndarray:
    """Map world-frame deltas into DefaultObs policy frame (blue x mirrored)."""
    out = np.asarray(world_delta, dtype=np.float64).copy()
    sx = np.where(state.team == ENGINE_RED, 1.0, -1.0)
    out[..., 0] *= sx
    return out


def chase_action(state, n_envs: int) -> np.ndarray:
    """Return (n_envs, n_players, 3) chase-the-ball actions for all players."""
    d_world = state.ball_pos[:, None, :] - state.player_pos
    d = _policy_frame_delta(state, d_world)
    dx = _discrete_dir(d[..., 0])
    dy = _discrete_dir(d[..., 1])
    kick = (np.linalg.norm(d_world, axis=-1) < 30).astype(np.int64)
    return np.stack([dx, dy, kick], -1)


def goalie_action(state, n_envs: int, goal_x: float = 370.0) -> np.ndarray:
    """Return (n_envs, n_players, 3) hold-the-line actions; steps out under threat."""
    ball = state.ball_pos
    players = state.player_pos
    n_players = players.shape[1]
    home_x = np.array([-goal_x + 85.0, goal_x - 85.0], dtype=np.float64)
    goal_centers = np.array([[-goal_x, 0.0], [goal_x, 0.0]], dtype=np.float64)

    targets = np.zeros_like(players)
    for pi in range(n_players):
        if pi == 0:
            threatened = ball[:, 0] < 120.0
        else:
            threatened = ball[:, 0] > -120.0

        tx_home = np.full(n_envs, home_x[pi])
        ty_home = np.clip(ball[:, 1], -160.0, 160.0)

        gx = goal_centers[pi, 0]
        tx_threat = gx + 0.55 * (ball[:, 0] - gx)
        ty_threat = 0.55 * ball[:, 1]

        targets[:, pi, 0] = np.where(threatened, tx_threat, tx_home)
        targets[:, pi, 1] = np.where(threatened, ty_threat, ty_home)

    d_world = targets - players
    d = _policy_frame_delta(state, d_world)
    dx = _discrete_dir(d[..., 0])
    dy = _discrete_dir(d[..., 1])
    ball_d = state.ball_pos[:, None, :] - players
    kick = (np.linalg.norm(ball_d, axis=-1) < 32).astype(np.int64)
    return np.stack([dx, dy, kick], -1)


def sample_scripted_opponents(
    rng: np.random.Generator,
    n_envs: int,
    chase_frac: float,
    goalie_frac: float,
    idle_frac: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mutually exclusive per-env masks for chase, goalie, and idle opponents."""
    chase_frac = max(0.0, chase_frac)
    goalie_frac = max(0.0, goalie_frac)
    idle_frac = max(0.0, idle_frac)
    total_frac = chase_frac + goalie_frac + idle_frac
    if total_frac > 1.0:
        total = total_frac
        chase_frac /= total
        goalie_frac /= total
        idle_frac /= total
    r = rng.random(n_envs)
    chase = r < chase_frac
    goalie = (r >= chase_frac) & (r < chase_frac + goalie_frac)
    idle = (r >= chase_frac + goalie_frac) & (r < chase_frac + goalie_frac + idle_frac)
    return chase, goalie, idle


def idle_action(state, n_envs: int) -> np.ndarray:
    """Return (n_envs, n_players, 3) no-op actions for all players."""
    n_players = state.player_pos.shape[1]
    # dx=1->0, dy=1->0, kick=0
    out = np.zeros((n_envs, n_players, 3), dtype=np.int64)
    out[..., 0] = 1
    out[..., 1] = 1
    out[..., 2] = 0
    return out


def apply_scripted_opponents(
    acts: np.ndarray,
    opp_pos: np.ndarray,
    state,
    n_envs: int,
    n_players: int,
    chase_envs: np.ndarray,
    goalie_envs: np.ndarray,
    idle_envs: np.ndarray,
    *,
    goal_x: float = 370.0,
) -> None:
    flat = n_players * n_envs
    if chase_envs.any():
        chase_flat = chase_action(state, n_envs).reshape(flat, 3)
        acts[opp_pos[chase_envs]] = chase_flat[opp_pos[chase_envs]]
    if goalie_envs.any():
        goalie_flat = goalie_action(state, n_envs, goal_x=goal_x).reshape(flat, 3)
        acts[opp_pos[goalie_envs]] = goalie_flat[opp_pos[goalie_envs]]
    if idle_envs.any():
        idle_flat = idle_action(state, n_envs).reshape(flat, 3)
        acts[opp_pos[idle_envs]] = idle_flat[opp_pos[idle_envs]]


def _scripted_opponent_slice(opponent: str, state, n_envs: int, *, goal_x: float) -> np.ndarray:
    if opponent == "chase":
        return chase_action(state, n_envs)[:, 1:2]
    if opponent == "goalie":
        return goalie_action(state, n_envs, goal_x=goal_x)[:, 1:2]
    raise ValueError(f"Unknown eval opponent: {opponent!r} (use chase or goalie)")


@torch.no_grad()
def eval_vs_opponent(
    model: Policy,
    cfg: TrainConfig,
    opponent: str | None = None,
    n_envs: int = 256,
    steps: int = 400,
) -> tuple[int, int]:
    """Simulate goals for red (learner) vs a scripted blue opponent."""
    opponent = opponent or cfg.eval_opponent
    if opponent == "mix":
        raise ValueError('eval_vs_opponent does not support opponent="mix" (call eval_vs_mix instead)')
    env = make_default_env(n_envs, 1, 1, kick_values=model.head_k.out_features)
    obs = env.reset()
    rg = bg = 0
    od = obs.shape[-1]
    for _ in range(steps):
        red = model.act(torch.as_tensor(obs[:, :1].reshape(-1, od), dtype=torch.float32))[0]
        red = red.numpy().reshape(n_envs, 1, 3)
        blue = _scripted_opponent_slice(opponent, env.prev_state, n_envs, goal_x=cfg.goal_x)
        full = np.concatenate([red, blue], axis=1)
        obs, rew, term, trunc = env.step(full)
        d = term | trunc
        if d.any():
            rr = rew[d, 0]
            rg += int((rr > 1.0).sum())
            bg += int((rr < -1.0).sum())
    return rg, bg


@torch.no_grad()
def eval_vs_chase(model: Policy, cfg: TrainConfig, n_envs: int = 256, steps: int = 400) -> tuple[int, int]:
    return eval_vs_opponent(model, cfg, "chase", n_envs=n_envs, steps=steps)

@torch.no_grad()
def eval_vs_mix(
    model: Policy,
    cfg: TrainConfig,
    *,
    n_envs: int = 256,
    steps: int = 400,
    repeats: int | None = None,
) -> dict:
    """Composite eval metric for promotion (goalie + chase). Averages `repeats` runs."""
    n_rep = max(1, int(repeats if repeats is not None else cfg.eval_mix_repeats))
    rg_g = bg_g = rg_c = bg_c = 0
    for _ in range(n_rep):
        a, b = eval_vs_opponent(model, cfg, "goalie", n_envs=n_envs, steps=steps)
        c, d = eval_vs_opponent(model, cfg, "chase", n_envs=n_envs, steps=steps)
        rg_g += a
        bg_g += b
        rg_c += c
        bg_c += d
    rg_g = int(round(rg_g / n_rep))
    bg_g = int(round(bg_g / n_rep))
    rg_c = int(round(rg_c / n_rep))
    bg_c = int(round(bg_c / n_rep))
    net_goalie = rg_g - bg_g
    net_chase = rg_c - bg_c
    mix = cfg.eval_mix_goalie_weight * net_goalie + cfg.eval_mix_chase_weight * net_chase
    return {
        "eval_opponent": "mix",
        "net_mix": float(mix),
        "goalie": {"red_goals": rg_g, "blue_goals": bg_g, "net": int(net_goalie)},
        "chase": {"red_goals": rg_c, "blue_goals": bg_c, "net": int(net_chase)},
        "weights": {"goalie": float(cfg.eval_mix_goalie_weight), "chase": float(cfg.eval_mix_chase_weight)},
        "repeats": n_rep,
    }


@dataclass
class TrainResult:
    best_net: float
    checkpoint_path: Path | None
    metrics: list[dict]


def train_ppo(
    cfg: TrainConfig,
    iters: int,
    out_dir: Path,
    *,
    resume_state: dict | None = None,
    on_iter: Callable[[int, dict], None] | None = None,
    promote_fn: Callable[[float], bool] | None = None,
) -> TrainResult:
    """Run PPO self-play; save best checkpoint to out_dir/model.pt."""
    env = make_default_env(cfg.n_envs, 1, 1, kick_values=cfg.kick_values)
    obs_dim = env.obs_dim
    p = env.n_players

    model = Policy(obs_dim, cfg.hidden, cfg.depth, n_kick=cfg.kick_values).to(DEVICE)
    if resume_state:
        model.load_state_dict(resume_state)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    learner_side = np.zeros(cfg.n_envs, dtype=np.int64)
    learner_side[cfg.n_envs // 2 :] = 1
    lp, op = [], []
    for e in range(cfg.n_envs):
        mine, theirs = ([0], [1]) if learner_side[e] == 0 else ([1], [0])
        lp.append(e * p + np.array(mine))
        op.append(e * p + np.array(theirs))
    learner_pos = np.concatenate(lp)
    opp_pos = np.concatenate(op)
    learner_pos_t = torch.as_tensor(learner_pos)
    opp_pos_t = torch.as_tensor(opp_pos)
    opp_model = Policy(obs_dim, cfg.hidden, cfg.depth, n_kick=cfg.kick_values).to(DEVICE)
    pool: list[dict] = []
    b = len(learner_pos)

    def snapshot():
        return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    s = {
        k: torch.zeros(cfg.t, b, *shape)
        for k, shape in {
            "obs": (obs_dim,),
            "bins": (3,),
            "logp": (),
            "val": (),
            "rew": (),
            "done": (),
        }.items()
    }
    s["bins"] = s["bins"].long()

    obs = env.reset().reshape(p * cfg.n_envs, obs_dim)
    rng = np.random.default_rng(0)
    best = -(10**9)
    best_eval = best
    metrics: list[dict] = []
    saved_path: Path | None = None
    out_dir.mkdir(parents=True, exist_ok=True)

    for it in range(1, iters + 1):
        frac = (it - 1) / max(1, iters - 1)
        lr_now = cfg.lr * (1 - frac) + 1e-4 * frac
        for g in opt.param_groups:
            g["lr"] = lr_now
        ent_coef = cfg.ent_coef * (1 - frac) + 0.005 * frac

        use_pool = pool and rng.random() < cfg.pool_opponent_frac
        opp_model.load_state_dict(pool[rng.integers(len(pool))] if use_pool else snapshot())
        chase_envs, goalie_envs, idle_envs = sample_scripted_opponents(
            rng, cfg.n_envs, cfg.chase_opponent_frac, cfg.goalie_opponent_frac, cfg.idle_opponent_frac
        )

        prev_ball = env.prev_state.ball_pos.copy()
        prev_learners = env.prev_state.player_pos[np.arange(cfg.n_envs), learner_side].copy()

        for t in range(cfg.t):
            o = torch.as_tensor(obs, dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                bins, logp, val = model.act(o[learner_pos_t])
                s["obs"][t], s["bins"][t], s["logp"][t], s["val"][t] = o[learner_pos_t], bins, logp, val
            acts = np.empty((p * cfg.n_envs, 3), dtype=np.int64)
            acts[learner_pos] = bins.numpy()
            with torch.no_grad():
                acts[opp_pos] = opp_model.act(o[opp_pos_t])[0].numpy()
            apply_scripted_opponents(
                acts,
                opp_pos,
                env.prev_state,
                cfg.n_envs,
                p,
                chase_envs,
                goalie_envs,
                idle_envs,
                goal_x=cfg.goal_x,
            )
            nobs, rew, term, trunc = env.step(acts.reshape(cfg.n_envs, p, 3))
            obs = nobs.reshape(p * cfg.n_envs, obs_dim)
            done = np.repeat((term | trunc).astype(np.float32), p)
            learner_rew = rew.reshape(p * cfg.n_envs)[learner_pos]
            if (
                cfg.defend_reward_coef > 0
                or cfg.attack_reward_coef > 0
                or cfg.finish_reward_coef > 0
                or cfg.kick_finish_reward_coef > 0
                or cfg.territory_reward_coef > 0
                or cfg.approach_reward_coef > 0
                or cfg.ball_progress_reward_coef > 0
                or cfg.stall_penalty_coef > 0
            ):
                st = env.prev_state
                l_players = st.player_pos[np.arange(cfg.n_envs), learner_side]
                opp_players = st.player_pos[np.arange(cfg.n_envs), 1 - learner_side]
                attacking_red = learner_side == 0
                learner_bins = bins.cpu().numpy()
                if cfg.defend_reward_coef > 0:
                    dr = defend_rewards_batch(
                        st.ball_pos,
                        l_players,
                        attacking_red,
                        cfg.goal_x,
                    )
                    learner_rew = learner_rew + cfg.defend_reward_coef * dr
                if cfg.attack_reward_coef > 0:
                    ar = attack_rewards_batch(
                        st.ball_pos,
                        l_players,
                        attacking_red,
                        cfg.goal_x,
                    )
                    learner_rew = learner_rew + cfg.attack_reward_coef * ar
                if cfg.finish_reward_coef > 0:
                    fr = finish_rewards_batch(
                        st.ball_pos,
                        l_players,
                        opp_players,
                        attacking_red,
                        cfg.goal_x,
                    )
                    learner_rew = learner_rew + cfg.finish_reward_coef * fr
                if cfg.kick_finish_reward_coef > 0:
                    learner_kick = learner_bins[:, 2]
                    kfr = kick_finish_rewards_batch(
                        st.ball_pos,
                        l_players,
                        opp_players,
                        attacking_red,
                        cfg.goal_x,
                        learner_kick,
                    )
                    learner_rew = learner_rew + cfg.kick_finish_reward_coef * kfr
                if cfg.territory_reward_coef > 0:
                    tr = territory_rewards_batch(st.ball_pos, attacking_red)
                    learner_rew = learner_rew + cfg.territory_reward_coef * tr
                if cfg.approach_reward_coef > 0:
                    ar_app = approach_rewards_batch(
                        st.ball_pos,
                        l_players,
                        learner_bins,
                        attacking_red,
                        prev_learner_pos=prev_learners,
                    )
                    learner_rew = learner_rew + cfg.approach_reward_coef * ar_app
                if cfg.ball_progress_reward_coef > 0:
                    bpr = ball_progress_rewards_batch(
                        st.ball_pos,
                        prev_ball,
                        l_players,
                        attacking_red,
                        cfg.goal_x,
                    )
                    learner_rew = learner_rew + cfg.ball_progress_reward_coef * bpr
                if cfg.stall_penalty_coef > 0:
                    # Penalize idling far from the ball OR freezing on it without kicking.
                    penalty = freeze_penalties_batch(st.ball_pos, l_players, learner_bins)
                    learner_rew = learner_rew - cfg.stall_penalty_coef * penalty
            s["rew"][t] = torch.as_tensor(learner_rew)
            s["done"][t] = torch.as_tensor(done[learner_pos])
            prev_ball = env.prev_state.ball_pos.copy()
            prev_learners = env.prev_state.player_pos[np.arange(cfg.n_envs), learner_side].copy()
            # After a reset, progress vs the previous episode's last state is meaningless.
            reset_envs = (term | trunc).astype(bool)
            if reset_envs.any():
                prev_ball[reset_envs] = env.prev_state.ball_pos[reset_envs]
                prev_learners[reset_envs] = env.prev_state.player_pos[
                    np.arange(cfg.n_envs)[reset_envs], learner_side[reset_envs]
                ]

        if it % cfg.snapshot_every == 0:
            pool.append(snapshot())
            if len(pool) > cfg.pool_size:
                pool.pop(0)

        with torch.no_grad():
            last_val = model(torch.as_tensor(obs, dtype=torch.float32)[learner_pos_t])[3]
        adv = torch.zeros(cfg.t, b)
        last = torch.zeros(b)
        for t in reversed(range(cfg.t)):
            nnt = 1.0 - s["done"][t]
            nv = last_val if t == cfg.t - 1 else s["val"][t + 1]
            delta = s["rew"][t] + cfg.gamma * nv * nnt - s["val"][t]
            last = delta + cfg.gamma * cfg.lam * nnt * last
            adv[t] = last
        ret = adv + s["val"]

        bo, bb = s["obs"].reshape(cfg.t * b, obs_dim), s["bins"].reshape(cfg.t * b, 3)
        bl, ba, br = s["logp"].reshape(-1), adv.reshape(-1), ret.reshape(-1)
        ba = (ba - ba.mean()) / (ba.std() + 1e-8)
        idx = np.arange(cfg.t * b)
        mb = (cfg.t * b) // cfg.n_minibatches
        for _ in range(cfg.epochs):
            rng.shuffle(idx)
            for start in range(0, cfg.t * b, mb):
                mi = torch.as_tensor(idx[start : start + mb])
                lp_out, ent, v = model.evaluate(bo[mi], bb[mi])
                ratio = (lp_out - bl[mi]).exp()
                a = ba[mi]
                pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
                vl = 0.5 * (v - br[mi]).pow(2).mean()
                loss = pl + cfg.vf_coef * vl - ent_coef * ent.mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad)
                opt.step()

        row = {"iter": it, "lr": lr_now}
        if it % cfg.eval_every == 0 or it == iters:
            if cfg.eval_opponent == "mix":
                mix = eval_vs_mix(model, cfg)
                net = float(mix["net_mix"])
                best_eval = max(best_eval, net)
                row.update(
                    {
                        "eval_opponent": "mix",
                        "net_eval": net,
                        "net_goalie": int(mix["goalie"]["net"]),
                        "net_chase": int(mix["chase"]["net"]),
                        "goalie_red": int(mix["goalie"]["red_goals"]),
                        "goalie_blue": int(mix["goalie"]["blue_goals"]),
                        "chase_red": int(mix["chase"]["red_goals"]),
                        "chase_blue": int(mix["chase"]["blue_goals"]),
                        "eval_mix_weights": mix["weights"],
                    }
                )
                rg = int(mix["goalie"]["red_goals"])
                bg = int(mix["goalie"]["blue_goals"])
            else:
                rg, bg = eval_vs_opponent(model, cfg)
                net = float(rg - bg)
                best_eval = max(best_eval, net)
                row.update(
                    {
                        "red_goals": rg,
                        "blue_goals": bg,
                        "eval_opponent": cfg.eval_opponent,
                        "net_eval": net,
                    }
                )
            tag = ""
            # Always persist the best checkpoint of *this run* under out_dir.
            # Whether Modal copies it to /models/latest is decided in train_modal.
            if net > best:
                best = net
                import torch as _torch

                from training.checkpoint_store import model_path, write_meta

                _torch.save(model.state_dict(), model_path(out_dir))
                write_meta(
                    out_dir,
                    {
                        "obs_dim": obs_dim,
                        "hidden": cfg.hidden,
                        "depth": cfg.depth,
                        "kick_values": cfg.kick_values,
                        "stadium": cfg.stadium,
                        "eval_opponent": cfg.eval_opponent,
                        "best_eval_net": best,
                        "iter": it,
                    },
                )
                saved_path = model_path(out_dir)
                tag = " <- saved"
            if promote_fn is not None:
                # Track historical bar for Modal (side effect); does not gate save-to-run.
                promote_fn(net)
            row["saved"] = bool(tag)
            if cfg.eval_opponent == "mix":
                print(
                    f"it {it:4d} | lr {lr_now:.1e} | vs mix "
                    f"(net {net:+.1f}, goalie {row['net_goalie']:+d}, chase {row['net_chase']:+d}){tag}"
                )
            else:
                print(
                    f"it {it:4d} | lr {lr_now:.1e} | vs {cfg.eval_opponent} "
                    f"{rg:3d}:{bg:<3d} (net {int(net):+d}){tag}"
                )

        metrics.append(row)
        if on_iter:
            on_iter(it, row)

    return TrainResult(best_net=best_eval, checkpoint_path=saved_path, metrics=metrics)
