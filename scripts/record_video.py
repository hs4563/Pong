"""Record a GIF of a trained agent (right, blue) playing an opponent (left).

Usage:
    python scripts/record_video.py results/runs/regime__selfplay__s0 --opponent late:0.7
    python scripts/record_video.py results/runs/regime__scripted__s0 \
        --vs results/runs/regime__selfplay__s0          # agent vs agent
"""
import argparse
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from evaluate_all import load  # noqa: E402
from pong_rl.env import VecPong, PADDLE_HALF  # noqa: E402
from pong_rl.opponents import make_scripted, PolicyOpponent  # noqa: E402
from pong_rl.ppo import env_kwargs  # noqa: E402

W, H, PAD_W, BALL = 240, 160, 4, 4


def frame(env, score):
    img = Image.new("RGB", (W, H), (25, 25, 25))
    d = ImageDraw.Draw(img)
    d.line([(W // 2, 0), (W // 2, H)], fill=(70, 70, 70))
    def py(y):  # env y (up) -> image y (down)
        return (1 - y) * H
    ph = PADDLE_HALF * H
    d.rectangle([0, py(env.left_y[0]) - ph, PAD_W, py(env.left_y[0]) + ph], fill=(244, 114, 48))
    d.rectangle([W - PAD_W, py(env.right_y[0]) - ph, W, py(env.right_y[0]) + ph], fill=(37, 125, 224))
    bx, by = env.bx[0] * W, py(env.by[0])
    d.ellipse([bx - BALL / 2, by - BALL / 2, bx + BALL / 2, by + BALL / 2], fill=(240, 240, 240))
    d.text((W // 2 - 30, 4), f"{score[1]}   {score[0]}", fill=(200, 200, 200))
    return np.array(img)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--opponent", default="tracker:0.5")
    ap.add_argument("--vs", default=None, help="run dir of an agent to play against")
    ap.add_argument("--points", type=int, default=5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    cfg, agent = load(a.run)
    opp = PolicyOpponent(load(a.vs)[1]) if a.vs else make_scripted(a.opponent, seed=a.seed)
    env = VecPong(1, seed=a.seed, **env_kwargs(cfg))
    obs, _ = env.reset()
    frames, score, steps = [], [0, 0], 0
    while sum(score) < a.points and steps < 3000:
        if steps % 2 == 0:
            frames.append(frame(env, score))
        act = agent.act(torch.as_tensor(obs)).numpy()
        obs, _, r, done, _ = env.step(act, opp.act(env))
        if done[0] and r[0] != 0:
            score[0 if r[0] > 0 else 1] += 1
        steps += 1
    vs = os.path.basename(a.vs) if a.vs else a.opponent.replace(":", "")
    out = a.out or os.path.join(ROOT, "videos", f"{os.path.basename(a.run)}_vs_{vs}.gif")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    imageio.mimsave(out, frames, duration=1 / 30, loop=0)
    print(f"saved {out}  (agent {score[0]} - {score[1]} opponent)")


if __name__ == "__main__":
    main()
