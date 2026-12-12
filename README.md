# Who should a Pong agent practice against? Overfitting to the opponent in reinforcement learning

**Deep Learning, Project 3 (Fall 2026).** Team: _[names]_. Report: _[link]_

![Self-play agent (blue, right) vs a held-out opponent (orange, left)](videos/regime__selfplay__s0_vs_late0.7.gif)

## Research question

We train a PPO agent to play Pong. When the agent learns against **one fixed, scripted opponent**, does it learn *Pong*, or does it learn *how to beat that particular opponent*? We also test whether **self-play** (training against frozen copies of itself) produces a policy that generalizes to opponents it has never seen.

## Summary of findings (5 seeds per setting)

Score is P(win point) − P(lose point) and ranges from −1 to 1.

1. **Agents trained against the scripted opponent overfit to it.** Against their training opponent they score **+0.69**. Against a held-out opponent that only reacts once the ball reaches its half, they score **+0.36 ± 0.24**, with large differences between seeds (from +0.08 to +0.64). During training, the score against the held-out opponent *peaks after about 0.8M steps and then declines*, while the score against the training opponent stays roughly flat (Fig. 1).
2. **Self-play fixes this.** With the same network, the same number of environment steps and the same PPO hyperparameters, self-play agents score **+0.88 ± 0.02** against the held-out opponent (Welch's t-test p = 0.008). They are also better against the training opponent of the scripted-trained agents (+0.79 vs +0.69, p = 0.007). Head to head, self-play agents beat scripted-trained agents **+0.51** on average (Fig. 6).
3. **Diagnostic: the overfitting goes through the opponent-paddle input.** At test time we hide the opponent's paddle position from the agent by replacing it with the court centre.
   - For scripted-trained agents, this **does not change** performance against the training opponent.
   - It **raises** their held-out score in 14 of 15 agents (from +0.19 to +0.79 on average; Wilcoxon p = 0.0002).
   - Self-play agents are unaffected either way (Fig. 9).

   So the scripted-trained policies rely on a feature that is uninformative for winning but predictable for one specific opponent: a *spurious feature*.
4. **Negative result 1: velocity information is not needed.** We expected removing the ball's velocity from the observation (position only) to hurt badly. Against the training opponent it did not (+0.76 vs +0.69). However, position-only agents generalize *worst* of all (−0.21 ± 0.58 against the held-out opponent).
5. **Negative result 2: the opponent pool does not matter here.** Sampling self-play opponents from a pool of past snapshots performs the same as always playing the latest snapshot (all p > 0.25). In a game this simple we saw no strategy cycling.
6. **Failure case:** no agent learns to beat an opponent that *predicts* where the ball will land. Most of those points end in rallies that last until the 600-step limit (Fig. 8), and self-play agents playing *each other* draw 86% of points.

Full tables: [`results/summary.md`](results/summary.md). Statistical tests: [`notebooks/analysis.ipynb`](notebooks/analysis.ipynb).

## Setup

### Environment (`pong_rl/env.py`)
A Pong game written for this project. It runs from the game state rather than pixels, and N games are simulated at once with numpy.
- The court is the unit square. Each paddle covers 0.2 of the court height and moves 0.04 per step. There are 3 actions: up, stay, down.
- The ball is served at speed 0.03 at a random angle within ±30°. Where it hits the paddle sets its rebound angle, up to ±60° (as in classic Pong). It speeds up by 5% per hit, up to 1.5× its serve speed.
- **One episode is one point:** reward +1 if the opponent misses and −1 if the agent misses. Points are cut off at 600 steps, which counts as a draw with reward 0.
- Observations are given from each player's own perspective (the x-axis is mirrored for the left player). That lets one network play either side, which is what makes self-play simple.

| `obs_mode` | features |
|---|---|
| `full` (default) | ball x, y, vx, vy, own paddle y, opponent paddle y |
| `pos` | ball x, y, own paddle y, opponent paddle y (no velocity) |
| `stack2` | `pos` for the current and the previous frame |
| `noopp` | `full` without the opponent paddle y |

### Opponents (`pong_rl/opponents.py`)
Scripted opponents have a *speed* s. Each step they move with probability s, so their average paddle speed is s × 0.04. A full-speed opponent is nearly unbeatable. A speed-0.5 opponent can only be beaten with steep, angled shots, so the agent has to learn to attack, not just return the ball.

| opponent | role | behaviour |
|---|---|---|
| `tracker:0.5` | **training opponent** | follows the ball's height while the ball approaches; otherwise returns to the centre |
| `tracker:0.7` | harder | same strategy, faster |
| `late:0.7` | held-out | reacts only once the ball is in its own half; otherwise stays still |
| `predictor:0.5` | held-out | computes where the ball will arrive (including wall bounces) and moves there early |
| `random` | held-out | random actions |

### Agent and training (`pong_rl/agent.py`, `pong_rl/ppo.py`)
PPO with the clipped objective and GAE, structured like CleanRL's single-file `ppo.py`. The policy and value function are separate MLPs (two hidden layers of 64 units, tanh).

| hyperparameter | value | hyperparameter | value |
|---|---|---|---|
| total env steps | 2,000,000 | parallel envs × rollout | 32 × 128 |
| learning rate | 2.5e-4, linear anneal | Adam eps | 1e-5 |
| γ / GAE λ | 0.99 / 0.95 | clip ε | 0.2 |
| epochs × minibatches | 4 × 4 | entropy / value coef. | 0.01 / 0.5 |
| max grad norm | 0.5 | self-play snapshot every | 10 updates (≈41k steps) |
| self-play pool size | 20 | P(latest snapshot) | 0.5 |

**Self-play:** in each rollout, the opponent is a frozen copy of the agent. With probability 0.5 it is the latest snapshot; otherwise it is a random older snapshot from the pool. Only the agent's own side generates training data, so **both regimes use exactly the same number of training samples** (2M per run).

### Evaluation protocol
In RL there is no fixed dataset, so the split is defined by **seeds and opponents** instead:
- **Training:** seeds 0–4, against the training opponent (or self-play).
- **Validation (during training):** every 200k steps, 256 points each against `tracker:0.5`, `late:0.7` and `predictor:0.5`. These produce the learning curves.
- **Test (final policies):** 1000 points against each of the 5 opponents, with environment and sampling seeds that differ from training. The agent samples from its stochastic policy, which is what PPO optimizes. Greedy (argmax) play tends to lock into repetitive rallies.
- Results are mean ± std across the 5 training seeds. Tests use Welch's t-test, paired t-tests or Wilcoxon tests, as noted.

**Design choices made before the main experiments**, using single pilot runs:
- the 5% ball speed-up per hit (without it, many points became endless rallies);
- stochastic rather than greedy evaluation.

One pilot run also previewed the self-play vs scripted gap. No hyperparameter was tuned on the held-out opponents.

## Experiments

| experiment | variants | what it tests | figures |
|---|---|---|---|
| `regime` (baseline vs extension) | scripted (`tracker:0.5`) vs self-play | does self-play generalize better? | 1, 2, 6, 8 |
| `obs` (controlled experiment 1) | `full`, `pos`, `stack2` (all vs `tracker:0.5`) | what information does the agent need? | 3, 4 |
| `pool` (controlled experiment 2) | snapshot pool vs latest snapshot only | does opponent sampling matter in self-play? | 7 |
| ball speed (robustness) | test at serve speeds 0.02–0.05 | robustness to a change in game physics | 5 |
| opponent masking (diagnostic) | hide the opponent paddle at test time | *why* does the scripted agent fail? | 9 |
| failure cases | win/draw/loss breakdown, GIFs | *how* do agents fail? | 8, `videos/` |
| `noopp` (follow-up) | train vs `tracker:0.5` with the opponent paddle removed from the observation | causal test of the masking result (prediction made before running it) | 10 |

| | |
|---|---|
| ![](figures/fig1_regime_learning.png) | |
| ![](figures/fig2_generalization.png) | ![](figures/fig9_mask_opponent.png) |
| ![](figures/fig3_obs_learning.png) | ![](figures/fig6_crossplay.png) |
| ![](figures/fig8_outcomes.png) | ![](figures/fig5_ball_speed.png) |

## Limitations
- The game is a simplified, state-based Pong, not Atari Pong from pixels.
- There are 5 seeds per setting. Some per-variant comparisons are underpowered, which is why we pool agents for the masking test.
- Only one training opponent was used for the scripted regime. A *mixture* of scripted opponents would be the natural middle ground between the two regimes and is not tested here.
- The ball speed experiment is confounded: a slower ball also makes the game easier for the *opponent*, so a lower score does not necessarily mean the agent got worse.
- Masking is a test-time intervention. We did not train agents that never see the opponent paddle, which would be the causal follow-up.
- Draws (600-step rallies) are scored as 0. Against strong opponents the score therefore reflects whether the agent can *attack*, not only whether it can defend.

## Repository structure

```
pong_rl/
  env.py            vectorized Pong (numpy)
  opponents.py      scripted opponents + frozen-policy opponent
  agent.py          actor-critic MLP
  ppo.py            PPO training loop, self-play, Config (all hyperparameters)
  evaluate.py       evaluation (win / draw / loss, opponent-paddle masking)
scripts/
  train.py          train one agent from the command line
  run_experiments.py  all experiments × 5 seeds (resumable)
  evaluate_all.py   final evaluation -> results/*.csv
  make_plots.py     figures/ + results/summary.md
  record_video.py   GIFs of games
results/
  runs/<exp>__<variant>__s<seed>/  config.json, history.csv, model.pt, train.log
  final_eval.csv, mask_eval.csv, speed_eval.csv, crossplay.csv, summary.md
figures/            all figures (PNG)
videos/             example games (GIF)
notebooks/analysis.ipynb   executed analysis + significance tests
```

## Reproducing

```bash
pip install -r requirements.txt

python scripts/run_experiments.py      # 30 runs (5 seeds), skips runs that exist
python scripts/evaluate_all.py         # final evaluation CSVs
python scripts/make_plots.py           # figures + results/summary.md
jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
```

**On Google Colab:** upload `pong-rl.zip` (the whole repository, not only the notebook), open `notebooks/analysis.ipynb`, and run all cells. The first cell unzips the repository and the notebook finds `results/` by itself. To run the experiments on Colab instead, use `!unzip -q pong-rl.zip`, `%cd pong-rl` and the commands above with a leading `!`.

Trained models and all results are already in `results/`, so the evaluation and plotting steps can be rerun without retraining. To rerun training, delete `results/runs/` first.

Other useful commands:
```bash
python scripts/train.py --opponent selfplay --seed 0 --out results/single_run   # one run
python scripts/run_experiments.py --exp regime --seeds 3 --steps 1000000       # smaller grid
python scripts/record_video.py results/runs/regime__selfplay__s0 --opponent late:0.7
python scripts/record_video.py results/runs/regime__scripted__s2 --vs results/runs/regime__selfplay__s0
```

**Compute:** everything runs on a CPU; no GPU is needed. On 2 CPU cores, one 2M-step run takes about 1.5 minutes (scripted) to 2 minutes (self-play). The full grid of 25 runs takes about 40 minutes with 2 parallel workers, and the final evaluation about 5 minutes. Training is seeded (`torch.manual_seed`, numpy generators), and evaluation is fully seeded.

## Acknowledgments
- The PPO implementation follows the structure of CleanRL's `ppo.py` (Huang et al., 2022, https://github.com/vwxyzjn/cleanrl). The environment, opponents, self-play and evaluation were written for this project.
- The code was written with the help of an AI coding assistant (Claude, Anthropic), as permitted by the course policy. The team reviewed the code and verified the results.

## References
- Schulman et al. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.
- Schulman et al. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. ICLR.
- Bansal et al. (2018). Emergent Complexity via Multi-Agent Competition. ICLR. (opponent sampling in self-play)
- Silver et al. (2017). Mastering the game of Go without human knowledge. Nature. (self-play)
- Lanctot et al. (2017). A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning. NeurIPS. (overfitting to opponents in multi-agent RL)
- Geirhos et al. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence. (spurious features)
- Huang et al. (2022). CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms. JMLR.
