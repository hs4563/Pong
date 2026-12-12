"""PPO (clipped objective + GAE) for vectorized Pong, with optional self-play.

The implementation follows the structure of CleanRL's single-file PPO
(https://github.com/vwxyzjn/cleanrl, ppo.py) adapted to our numpy VecPong
and to a frozen-opponent self-play scheme.

Training regimes (cfg.opponent):
    "tracker:0.5", "predictor:0.5", ...  -> fixed scripted opponent
    "selfplay"  -> each rollout the opponent is a frozen copy of the agent,
                   drawn from a pool of past snapshots: with probability
                   cfg.p_latest the newest snapshot, otherwise a uniformly
                   random older one (Bansal et al. 2018 style "opponent
                   sampling"). A snapshot is added every cfg.snapshot_every
                   updates; the pool keeps the last cfg.pool_size snapshots.
"""
import copy
import time
from dataclasses import dataclass, asdict, field

import numpy as np
import torch
import torch.nn as nn

from .agent import Agent
from .env import VecPong, OBS_DIMS
from .evaluate import evaluate
from .opponents import make_scripted, PolicyOpponent


@dataclass
class Config:
    seed: int = 0
    total_steps: int = 1_000_000        # agent environment steps (all envs)
    num_envs: int = 32
    num_steps: int = 128                # rollout length per env
    lr: float = 2.5e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    epochs: int = 4
    minibatches: int = 4
    hidden: int = 64
    # environment
    obs_mode: str = "full"
    ball_speed: float = 0.03
    max_steps: int = 600
    speedup: float = 1.05
    max_speedup: float = 1.5
    # opponent / self-play
    opponent: str = "tracker:0.5"
    snapshot_every: int = 10
    pool_size: int = 20
    p_latest: float = 0.5
    # evaluation during training
    eval_every: int = 50_000
    eval_points: int = 256
    eval_opponents: tuple = ("tracker:0.5", "predictor:0.5", "late:0.7")


def env_kwargs(cfg):
    return dict(ball_speed=cfg.ball_speed, obs_mode=cfg.obs_mode,
                max_steps=cfg.max_steps, speedup=cfg.speedup,
                max_speedup=cfg.max_speedup)


def train(cfg: Config, log=print):
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    torch.set_num_threads(1)

    env = VecPong(cfg.num_envs, seed=cfg.seed, **env_kwargs(cfg))
    agent = Agent(OBS_DIMS[cfg.obs_mode], hidden=cfg.hidden)
    opt = torch.optim.Adam(agent.parameters(), lr=cfg.lr, eps=1e-5)

    selfplay = cfg.opponent == "selfplay"
    if selfplay:
        pool = [copy.deepcopy(agent).eval()]
    else:
        scripted = make_scripted(cfg.opponent, seed=cfg.seed + 1)

    batch = cfg.num_envs * cfg.num_steps
    n_updates = cfg.total_steps // batch
    mb = batch // cfg.minibatches
    N, T = cfg.num_envs, cfg.num_steps
    obs_b = torch.zeros(T, N, env.obs_dim)
    act_b = torch.zeros(T, N, dtype=torch.long)
    logp_b = torch.zeros(T, N); rew_b = torch.zeros(T, N)
    done_b = torch.zeros(T, N); val_b = torch.zeros(T, N)

    obs, _ = env.reset()
    obs = torch.as_tensor(obs)
    history, recent = [], []
    next_eval, t0 = 0, time.time()

    def run_eval(step):
        row = {"step": step, "time": time.time() - t0}
        for name in cfg.eval_opponents:
            r = evaluate(agent, make_scripted(name, seed=999), cfg.eval_points,
                         env_kwargs(cfg))
            row[f"score_{name}"] = r["score"]
            row[f"win_{name}"] = r["win_rate"]
            row[f"hits_{name}"] = r["mean_hits"]
        row["train_win"] = float(np.mean([o > 0 for o in recent])) if recent else np.nan
        row["train_loss"] = float(np.mean([o < 0 for o in recent])) if recent else np.nan
        history.append(row)
        log(" ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                     for k, v in row.items()))

    for update in range(n_updates):
        step = update * batch
        if step >= next_eval:
            run_eval(step); next_eval += cfg.eval_every
        if cfg.anneal_lr:
            opt.param_groups[0]["lr"] = cfg.lr * (1 - update / n_updates)

        if selfplay:
            if rng.random() < cfg.p_latest or len(pool) == 1:
                opp_net = pool[-1]
            else:
                opp_net = pool[rng.integers(0, len(pool) - 1)]
            opponent = PolicyOpponent(opp_net, greedy=False)
        else:
            opponent = scripted

        # ---------------- rollout
        for t in range(T):
            with torch.no_grad():
                d = agent.dist(obs)
                a = d.sample()
                logp_b[t] = d.log_prob(a)
                val_b[t] = agent.value(obs)
            obs_b[t] = obs; act_b[t] = a
            o_r, _, r, done, info = env.step(a.numpy(), opponent.act(env))
            rew_b[t] = torch.as_tensor(r, dtype=torch.float32)
            done_b[t] = torch.as_tensor(done, dtype=torch.float32)
            obs = torch.as_tensor(o_r)
            if info:
                recent.extend(info["outcome"].tolist())
        recent = recent[-500:]

        # ---------------- GAE
        # done_b[t] marks that the transition at t ended the point, so we do not
        # bootstrap across it. Truncation (rare) is treated as terminal.
        with torch.no_grad():
            next_v = agent.value(obs)
            adv = torch.zeros(T, N); last = torch.zeros(N)
            for t in reversed(range(T)):
                nv = next_v if t == T - 1 else val_b[t + 1]
                nonterm = 1.0 - done_b[t]
                delta = rew_b[t] + cfg.gamma * nv * nonterm - val_b[t]
                last = delta + cfg.gamma * cfg.gae_lambda * nonterm * last
                adv[t] = last
            ret = adv + val_b

        # ---------------- PPO update
        bo, ba, blp = obs_b.reshape(-1, env.obs_dim), act_b.reshape(-1), logp_b.reshape(-1)
        badv, bret = adv.reshape(-1), ret.reshape(-1)
        for _ in range(cfg.epochs):
            perm = torch.randperm(batch)
            for s in range(0, batch, mb):
                i = perm[s:s + mb]
                newlp, ent, v = agent.evaluate_actions(bo[i], ba[i])
                ratio = (newlp - blp[i]).exp()
                A = badv[i]; A = (A - A.mean()) / (A.std() + 1e-8)
                pg = torch.max(-A * ratio, -A * ratio.clamp(1 - cfg.clip, 1 + cfg.clip)).mean()
                vl = 0.5 * ((v - bret[i]) ** 2).mean()
                loss = pg + cfg.vf_coef * vl - cfg.ent_coef * ent.mean()
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), cfg.max_grad_norm)
                opt.step()

        if selfplay and (update + 1) % cfg.snapshot_every == 0:
            pool.append(copy.deepcopy(agent).eval())
            pool = pool[-cfg.pool_size:]

    run_eval(n_updates * batch)
    return agent, history
