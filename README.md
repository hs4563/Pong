# Who Should a Pong Agent Practice Against? Opponent Overfitting in Self-Play vs Scripted Training

Deep Learning, Project 3 (Fall 2026). Author: Victor Si.

![Self-play agent (blue, right) playing a held-out opponent (orange, left)](videos/regime__selfplay__s0_vs_late0.7.gif)

## Research question

When a reinforcement learning agent trains against one fixed, scripted opponent, does it learn the game of Pong, or does it only learn how to beat that particular opponent? And does self-play, where the agent trains against frozen copies of itself, produce a policy that generalizes to opponents it has never seen?

## Summary of findings

All results use 5 training seeds per setting. Score is P(win point) − P(lose point), from −1 to 1.

Agents trained against the scripted opponent overfit to it. They score +0.69 against their training opponent but only +0.36 ± 0.24 against a held-out opponent that reacts only once the ball reaches its half, and their held-out score peaks after 0.8M training steps and then declines. Self-play agents, trained with the same network, the same number of samples and the same hyperparameters, score +0.88 ± 0.02 against that opponent (p = 0.008), are also better against the scripted agents' own training opponent (+0.79 vs +0.69), and beat scripted-trained agents head to head by +0.51.

The cause is the opponent's paddle. Hiding the opponent paddle's position from scripted-trained agents at test time leaves their training-opponent score unchanged but raises their held-out score in 14 of 15 agents, from +0.19 to +0.80 (Wilcoxon p = 0.0002). A follow-up experiment confirms this causally: agents trained without ever seeing the opponent's paddle score +0.69 against the training opponent and +0.74 against the held-out one, with all five seeds between +0.71 and +0.75.

Several common expectations did not hold. Self-play was more stable across seeds than scripted training, not less, and only 8–36% slower in wall-clock time. Removing the ball's velocity from the observation did not hurt against the training opponent, though it made generalization worse. Sampling self-play opponents from a pool of past snapshots performed the same as always playing the latest snapshot. No agent learned to beat an opponent that predicts where the ball will land; most of those points end in rallies that hit the 600-step limit.

Full tables are in [`results/summary.md`](results/summary.md) and the statistical tests in [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Setup

### Environment

The game is a simplified, state-based Pong written in numpy (`pong_rl/env.py`) that simulates many games in parallel. The court is the unit square, with the opponent's paddle at x = 0 and the agent's at x = 1. Each paddle covers 0.2 of the court height and moves 0.04 per step, with three actions: up, stay and down. The ball is served at speed 0.03 at a random angle within ±30°. Where it hits the paddle sets its rebound angle, up to ±60°, and it speeds up 5% per hit, up to 1.5 times its serve speed. One episode is one point, with reward +1 if the opponent misses and −1 if the agent misses; a point that lasts 600 steps is a draw with reward 0.

Observations are given from each player's own perspective, with the x-axis mirrored for the left player, so one network can play either side. This is what makes self-play simple.

| `obs_mode` | Features |
|---|---|
| `full` (default) | ball x, y, vx, vy, own paddle y, opponent paddle y |
| `pos` | ball x, y, own paddle y, opponent paddle y (no velocity) |
| `stack2` | `pos` for the current and the previous frame |
| `noopp` | `full` without the opponent paddle |

### Opponents

Scripted opponents (`pong_rl/opponents.py`) have a speed s: each step they move with probability s, so their average paddle speed is s × 0.04. A speed-0.5 opponent can only be beaten with steep, angled shots, so the agent has to learn to attack, not only to return the ball.

| Opponent | Role | Behaviour |
|---|---|---|
| `tracker:0.5` | Training opponent | Follows the ball's height while the ball approaches, otherwise returns to the centre |
| `tracker:0.7` | Harder variant | Same strategy, faster |
| `late:0.7` | Held-out | Reacts only once the ball is in its own half |
| `predictor:0.5` | Held-out | Moves early to where the ball will arrive, including wall bounces |
| `random` | Held-out | Random actions |

### Agent and training

The agent is trained with PPO, using the clipped objective and GAE (`pong_rl/ppo.py`), structured like CleanRL's single-file `ppo.py`. The policy and value function are separate MLPs with two hidden layers of 64 units and tanh activations.

| Hyperparameter | Value | Hyperparameter | Value |
|---|---|---|---|
| Total environment steps | 2,000,000 | Parallel envs × rollout length | 32 × 128 |
| Learning rate | 2.5e-4, linearly annealed | Adam epsilon | 1e-5 |
| Discount γ / GAE λ | 0.99 / 0.95 | PPO clip ε | 0.2 |
| Epochs × minibatches | 4 × 4 | Entropy / value coefficient | 0.01 / 0.5 |
| Max gradient norm | 0.5 | Self-play snapshot interval | 10 updates (41k steps) |
| Self-play pool size | 20 | Probability of latest snapshot | 0.5 |

In self-play, the opponent in each rollout is a frozen copy of the agent: the newest snapshot with probability 0.5, otherwise a random older one from the pool. Only the agent's own side produces training data, so both regimes train on exactly the same number of samples.

### Evaluation protocol

RL has no fixed dataset, so the split is by seeds and opponents. Agents are trained with seeds 0–4. During training they are evaluated every 200k steps for 256 points against three opponents, which gives the learning curves. Final policies are tested for 1000 points against each of the five opponents, using environment and sampling seeds not used in training. The agent samples from its stochastic policy, which is what PPO optimizes. Results are reported as mean ± std across seeds, with Welch's t-tests between groups and paired or Wilcoxon tests within agents.

Two design choices were fixed from pilot runs against the training opponent only: the 5% ball speed-up per hit, without which many points became endless rallies, and stochastic rather than greedy evaluation. No hyperparameter was tuned on the held-out opponents.

## Experiments

| Experiment | Variants | Question | Figures |
|---|---|---|---|
| `regime` | Scripted opponent vs self-play | Does self-play generalize better? | 1, 2, 6, 8 |
| `obs` | `full`, `pos`, `stack2` against the scripted opponent | What information does the agent need? | 3, 4 |
| `pool` | Snapshot pool vs latest snapshot only | Does opponent sampling matter in self-play? | 7 |
| Ball speed | Serve speeds 0.02–0.05 at test time | Is the policy robust to different physics? | 5 |
| Masking | Opponent paddle hidden at test time | Why do scripted-trained agents fail? | 9 |
| `noopp` | Opponent paddle removed during training | Causal test of the masking result | 10 |

| | |
|---|---|
| ![](figures/fig1_regime_learning.png) | ![](figures/fig2_generalization.png) |
| ![](figures/fig9_mask_opponent.png) | ![](figures/fig10_noopp.png) |
| ![](figures/fig3_obs_learning.png) | ![](figures/fig6_crossplay.png) |
| ![](figures/fig8_outcomes.png) | ![](figures/fig5_ball_speed.png) |

## Limitations

The game is a simplified, state-based Pong rather than Atari Pong from pixels, so the findings may not transfer to richer games. With 5 seeds per setting, some per-variant comparisons are underpowered. The scripted regime used a single training opponent; a mixture of scripted opponents would be the natural middle ground and was not tested. The ball-speed experiment is confounded, because a slower ball also makes the game easier for the opponent. Draws count as 0, so against strong opponents the score reflects the ability to attack as well as to defend.

## Repository structure

```
pong_rl/
  env.py              vectorized Pong (numpy)
  opponents.py        scripted opponents and the frozen-policy opponent
  agent.py            actor-critic MLP
  ppo.py              PPO training loop, self-play, Config with all hyperparameters
  evaluate.py         evaluation (win / draw / loss, opponent-paddle masking)
scripts/
  train.py            train one agent from the command line
  run_experiments.py  all experiments × 5 seeds (resumable)
  evaluate_all.py     final evaluation, writes results/*.csv
  make_plots.py       figures/ and results/summary.md
  record_video.py     GIFs of games
results/
  runs/<exp>__<variant>__s<seed>/   config.json, history.csv, model.pt, train.log
  final_eval.csv, mask_eval.csv, speed_eval.csv, crossplay.csv, summary.md
figures/              all figures
videos/               example games (GIF)
notebooks/analysis.ipynb   executed analysis and significance tests
```

## Reproducing the results

```bash
pip install -r requirements.txt

python scripts/run_experiments.py      # 30 runs (6 variants × 5 seeds); skips runs that already exist
python scripts/evaluate_all.py         # final evaluation CSVs
python scripts/make_plots.py           # figures and results/summary.md
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

Trained models and all results are already in `results/`, so the evaluation and plotting steps can be rerun without retraining. To retrain from scratch, delete `results/runs/` first.

On Google Colab, upload the whole repository as a zip, open `notebooks/analysis.ipynb` and run all cells; the notebook unzips the repository and finds `results/` by itself. To run the experiments on Colab, unzip the repository, change into it, and run the commands above with a leading `!`.

Other useful commands:

```bash
python scripts/train.py --opponent selfplay --seed 0 --out results/single_run
python scripts/run_experiments.py --exp regime --seeds 3 --steps 1000000
python scripts/record_video.py results/runs/regime__selfplay__s0 --opponent late:0.7
python scripts/record_video.py results/runs/regime__scripted__s2 --vs results/runs/regime__selfplay__s0
```

## Compute

Everything runs on a CPU and no GPU is needed. On two CPU cores, one 2M-step run takes 1.5 minutes for scripted training and up to 2 minutes for self-play. The full grid of 30 runs takes around 45 minutes with two parallel workers, and the final evaluation 5 minutes. Training is seeded with `torch.manual_seed` and numpy generators, and evaluation is fully seeded.

## Acknowledgments

The PPO implementation follows the structure of CleanRL's `ppo.py` (Huang et al., 2022, https://github.com/vwxyzjn/cleanrl). The environment, opponents, self-play scheme and evaluation were written for this project. The code was written with the help of an AI assistant (Claude, Anthropic); I reviewed the code and verified the results.

## References

Bansal, T., et al. (2018). Emergent Complexity via Multi-Agent Competition. ICLR.

Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence.

Huang, S., et al. (2022). CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms. JMLR.

Lanctot, M., et al. (2017). A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning. NeurIPS.

Schulman, J., et al. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. ICLR.

Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.

Silver, D., et al. (2017). Mastering the game of Go without human knowledge. Nature.
