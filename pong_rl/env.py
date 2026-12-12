"""Vectorized, state-based Pong.

N independent games are simulated at once with numpy arrays, which is much
faster on a CPU than N separate Python environment objects.

Court geometry (all units are fractions of the court):
    x in [0, 1], y in [0, 1]
    The LEFT paddle (opponent) sits at x = 0, the RIGHT paddle (agent) at x = 1.
    Paddles have half-height PADDLE_HALF and move PADDLE_SPEED per step.

Each episode is ONE POINT: it ends when a paddle misses the ball
(reward +1 to the agent if the opponent misses, -1 if the agent misses),
or is truncated after `max_steps` steps with reward 0.

Observations are always given from a player's own perspective (the env
mirrors the x-axis for the left player), so the same policy network can
play either side. This is what makes self-play straightforward.

Observation modes (`obs_mode`):
    "full"   : [ball_x, ball_y, ball_vx, ball_vy, my_y, opp_y]   (6 dims)
    "pos"    : [ball_x, ball_y, my_y, opp_y]                     (4 dims)
               -> no velocity: the task is partially observable
    "stack2" : "pos" for the current and the previous frame      (8 dims)
               -> velocity can be inferred from the difference
    "noopp"  : [ball_x, ball_y, ball_vx, ball_vy, my_y]          (5 dims)
               -> "full" without the opponent paddle: the agent never sees the opponent
"""
import numpy as np

PADDLE_HALF = 0.10      # paddle length is 0.2 of the court height
PADDLE_SPEED = 0.04     # per step
MAX_BOUNCE_ANGLE = np.deg2rad(60)  # ball angle when it hits the paddle edge
SERVE_ANGLE = np.deg2rad(30)       # serve angle is uniform in +-30 degrees

UP, STAY, DOWN = 0, 1, 2
ACTION_TO_DY = np.array([+1.0, 0.0, -1.0])
OBS_DIMS = {"full": 6, "pos": 4, "stack2": 8, "noopp": 5}
VEL_SCALE = 0.03  # fixed velocity normalizer, so a faster ball LOOKS faster


class VecPong:
    def __init__(self, num_envs=32, ball_speed=0.03, obs_mode="full",
                 max_steps=600, seed=0, speedup=1.0, max_speedup=1.5):
        assert obs_mode in OBS_DIMS
        self.n = num_envs
        self.ball_speed = ball_speed
        self.obs_mode = obs_mode
        self.obs_dim = OBS_DIMS[obs_mode]
        self.max_steps = max_steps
        # the ball gets `speedup` times faster on every paddle hit, up to
        # `max_speedup` times its serve speed (classic Pong behaviour)
        self.speedup, self.max_speedup = speedup, max_speedup
        self.rng = np.random.default_rng(seed)

        n = num_envs
        self.bx = np.zeros(n); self.by = np.zeros(n)
        self.vx = np.zeros(n); self.vy = np.zeros(n)
        self.right_y = np.zeros(n); self.left_y = np.zeros(n)
        self.t = np.zeros(n, dtype=np.int64)
        self.hits = np.zeros(n, dtype=np.int64)   # paddle hits in this point
        # previous-frame raw positions, for "stack2"
        self.prev = np.zeros((n, 4))

    # ------------------------------------------------------------------ reset
    def _serve(self, idx):
        k = len(idx)
        if k == 0:
            return
        self.bx[idx] = 0.5
        self.by[idx] = self.rng.uniform(0.3, 0.7, k)
        ang = self.rng.uniform(-SERVE_ANGLE, SERVE_ANGLE, k)
        direction = self.rng.choice([-1.0, 1.0], k)
        self.vx[idx] = direction * self.ball_speed * np.cos(ang)
        self.vy[idx] = self.ball_speed * np.sin(ang)
        self.right_y[idx] = 0.5
        self.left_y[idx] = 0.5
        self.t[idx] = 0
        self.hits[idx] = 0
        self.prev[idx] = self._raw_pos()[idx]

    def reset(self):
        self._serve(np.arange(self.n))
        return self.obs("right"), self.obs("left")

    # ----------------------------------------------------------- observation
    def _raw_pos(self):
        return np.stack([self.bx, self.by, self.right_y, self.left_y], axis=1)

    def obs(self, side):
        """Observation from `side`'s own perspective ("right" or "left")."""
        pos = self._raw_pos()
        prev = self.prev
        vx, vy = self.vx, self.vy
        if side == "left":  # mirror x and swap my/opp paddles
            pos = np.stack([1 - pos[:, 0], pos[:, 1], pos[:, 3], pos[:, 2]], 1)
            prev = np.stack([1 - prev[:, 0], prev[:, 1], prev[:, 3], prev[:, 2]], 1)
            vx = -vx
        # centre positions to roughly [-1, 1]
        p = 2 * pos - 1
        if self.obs_mode == "pos":
            return p.astype(np.float32)
        if self.obs_mode == "stack2":
            return np.concatenate([p, 2 * prev - 1], 1).astype(np.float32)
        v = np.stack([vx, vy], 1) / VEL_SCALE
        if self.obs_mode == "noopp":  # drop the opponent paddle (last column of p)
            return np.concatenate([p[:, :2], v, p[:, 2:3]], 1).astype(np.float32)
        return np.concatenate([p[:, :2], v, p[:, 2:]], 1).astype(np.float32)

    # ------------------------------------------------------------------ step
    def step(self, right_action, left_action):
        """Advance all games one step.

        Returns obs_right, obs_left, reward (to the RIGHT player), done,
        info dict with per-env 'hits' and 'outcome' (+1 right won the point,
        -1 left won, 0 truncated) for the envs that just finished.
        """
        self.prev = self._raw_pos()
        h = PADDLE_HALF
        self.right_y = np.clip(self.right_y + ACTION_TO_DY[right_action] * PADDLE_SPEED, h, 1 - h)
        self.left_y = np.clip(self.left_y + ACTION_TO_DY[left_action] * PADDLE_SPEED, h, 1 - h)

        self.bx += self.vx
        self.by += self.vy
        # top / bottom walls
        top = self.by > 1; self.by[top] = 2 - self.by[top]; self.vy[top] *= -1
        bot = self.by < 0; self.by[bot] = -self.by[bot]; self.vy[bot] *= -1

        reward = np.zeros(self.n)
        done = np.zeros(self.n, dtype=bool)
        speed = np.minimum(np.hypot(self.vx, self.vy) * self.speedup,
                           self.ball_speed * self.max_speedup)

        # right paddle (agent) at x = 1
        at_right = (self.bx >= 1) & (self.vx > 0)
        hit_r = at_right & (np.abs(self.by - self.right_y) <= h)
        miss_r = at_right & ~hit_r
        if hit_r.any():
            off = np.clip((self.by[hit_r] - self.right_y[hit_r]) / h, -1, 1)
            ang = off * MAX_BOUNCE_ANGLE
            self.bx[hit_r] = 2 - self.bx[hit_r]
            self.vx[hit_r] = -speed[hit_r] * np.cos(ang)
            self.vy[hit_r] = speed[hit_r] * np.sin(ang)
            self.hits[hit_r] += 1
        reward[miss_r] = -1; done[miss_r] = True

        # left paddle (opponent) at x = 0
        at_left = (self.bx <= 0) & (self.vx < 0)
        hit_l = at_left & (np.abs(self.by - self.left_y) <= h)
        miss_l = at_left & ~hit_l
        if hit_l.any():
            off = np.clip((self.by[hit_l] - self.left_y[hit_l]) / h, -1, 1)
            ang = off * MAX_BOUNCE_ANGLE
            self.bx[hit_l] = -self.bx[hit_l]
            self.vx[hit_l] = speed[hit_l] * np.cos(ang)
            self.vy[hit_l] = speed[hit_l] * np.sin(ang)
            self.hits[hit_l] += 1
        reward[miss_l] = +1; done[miss_l] = True

        self.t += 1
        trunc = (self.t >= self.max_steps) & ~done
        done |= trunc

        info = {}
        if done.any():
            idx = np.nonzero(done)[0]
            info = {"idx": idx, "hits": self.hits[idx].copy(),
                    "outcome": reward[idx].copy(), "length": self.t[idx].copy()}
            self._serve(idx)
        return self.obs("right"), self.obs("left"), reward, done, info
