"""Opponents that control the LEFT paddle.

Every opponent has `act(env) -> np.ndarray[int]` returning one action per game.

Scripted opponents read the true game state. Their "skill" is a speed
fraction: each step they move with probability `speed`, otherwise they stay,
so their average paddle speed is `speed * PADDLE_SPEED`. Because the ball's
vertical speed can reach ball_speed * sin(60 deg) ~= 0.026 > 0.5 * 0.04, a
speed-0.5 opponent can be beaten by steep, angled shots but not by
"just returning the ball". A full-speed tracker is essentially unbeatable.
"""
import numpy as np
import torch

from .env import UP, STAY, DOWN, PADDLE_HALF

DEADZONE = 0.02


def _move_towards(cur, target, rng, speed):
    a = np.full(cur.shape, STAY)
    a[target > cur + DEADZONE] = UP
    a[target < cur - DEADZONE] = DOWN
    lazy = rng.random(cur.shape) > speed
    a[lazy] = STAY
    return a


class Tracker:
    """Follows the ball's current height while the ball is approaching,
    otherwise drifts back to the centre. The training opponent."""
    def __init__(self, speed=0.5, seed=0):
        self.speed, self.rng = speed, np.random.default_rng(seed)
        self.name = f"tracker{speed}"

    def act(self, env):
        target = np.where(env.vx < 0, env.by, 0.5)
        return _move_towards(env.left_y, target, self.rng, self.speed)


class LateTracker(Tracker):
    """Only reacts once the ball is in its half (held-out opponent)."""
    def __init__(self, speed=0.7, seed=0):
        super().__init__(speed, seed)
        self.name = f"late{speed}"

    def act(self, env):
        target = np.where((env.vx < 0) & (env.bx < 0.5), env.by, env.left_y)
        return _move_towards(env.left_y, target, self.rng, self.speed)


class Predictor:
    """Computes where the ball will cross x = 0 (including wall bounces)
    and moves there early. Qualitatively different from the training
    opponent (held-out)."""
    def __init__(self, speed=0.5, seed=0):
        self.speed, self.rng = speed, np.random.default_rng(seed)
        self.name = f"predictor{speed}"

    def act(self, env):
        steps = np.where(env.vx < 0, env.bx / np.maximum(-env.vx, 1e-8), 0.0)
        y = env.by + env.vy * steps
        y = np.abs(y) % 2.0                # unfold wall reflections
        y = np.where(y > 1, 2 - y, y)
        target = np.where(env.vx < 0, y, 0.5)
        return _move_towards(env.left_y, target, self.rng, self.speed)


class RandomOpponent:
    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)
        self.name = "random"

    def act(self, env):
        return self.rng.integers(0, 3, env.n)


class PolicyOpponent:
    """A (frozen) neural policy playing the left side via mirrored observations."""
    def __init__(self, agent, greedy=False, name="policy"):
        self.agent, self.greedy, self.name = agent, greedy, name

    @torch.no_grad()
    def act(self, env):
        obs = torch.as_tensor(env.obs("left"))
        return self.agent.act(obs, greedy=self.greedy).numpy()


def make_scripted(name, seed=0):
    kind, _, speed = name.partition(":")
    speed = float(speed) if speed else None
    if kind == "tracker":
        return Tracker(speed or 0.5, seed)
    if kind == "late":
        return LateTracker(speed or 0.7, seed)
    if kind == "predictor":
        return Predictor(speed or 0.5, seed)
    if kind == "random":
        return RandomOpponent(seed)
    raise ValueError(name)
