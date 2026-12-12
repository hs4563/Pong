"""Evaluate a trained agent (right paddle) against an opponent (left paddle)."""
import numpy as np
import torch

from .env import VecPong


# indices of the opponent-paddle features in each observation mode
OPP_IDX = {"full": [5], "pos": [3], "stack2": [3, 7], "noopp": []}


@torch.no_grad()
def evaluate(agent, opponent, n_points=400, env_kwargs=None, seed=12345,
             greedy=False, num_envs=64, mask_opponent=False):
    """Play `n_points` points and report outcome statistics.

    win_rate   : fraction of points won by the agent
    loss_rate  : fraction lost
    draw_rate  : fraction truncated after max_steps (long rallies)
    mean_hits  : average paddle hits per point (rally length)
    score      : win_rate - loss_rate, in [-1, 1]

    mask_opponent=True replaces the opponent-paddle feature(s) of the agent's
    observation with the court centre (a diagnostic: how much does the agent
    rely on watching the opponent?). The game itself is unchanged.

    By default the agent SAMPLES from its policy (greedy=False), i.e. it is
    evaluated as the stochastic policy that PPO actually optimizes. Greedy
    (argmax) play can lock into repetitive deterministic rallies.
    """
    torch.manual_seed(seed)  # the agent's action sampling is reproducible
    env = VecPong(num_envs, seed=seed, **(env_kwargs or {}))
    obs, _ = env.reset()
    outcomes, hits = [], []
    while len(outcomes) < n_points:
        if mask_opponent:
            obs = obs.copy(); obs[:, OPP_IDX[env.obs_mode]] = 0.0
        a = agent.act(torch.as_tensor(obs), greedy=greedy).numpy()
        b = opponent.act(env)
        obs, _, _, _, info = env.step(a, b)
        if info:
            outcomes.extend(info["outcome"].tolist())
            hits.extend(info["hits"].tolist())
    o = np.array(outcomes[:n_points]); h = np.array(hits[:n_points])
    return {"win_rate": float((o > 0).mean()), "loss_rate": float((o < 0).mean()),
            "draw_rate": float((o == 0).mean()), "mean_hits": float(h.mean()),
            "score": float((o > 0).mean() - (o < 0).mean())}
