# Who Should a Pong Agent Practice Against? Opponent Overfitting in Self-Play vs Scripted Training

Team: Victor Si &nbsp;·&nbsp; Code: [https://github.com/hs4563/Pong](https://github.com/hs4563/Pong)

## Abstract

We ask whether a reinforcement learning agent trained against one fixed, scripted opponent learns the game or only learns to beat that opponent. We train PPO agents on a simplified Pong, either against a scripted opponent or by self-play. Both reach similar skill against the scripted opponent, but against an opponent neither has seen, scripted-trained agents score +0.36 ± 0.24 (score = P(win point) − P(lose point)) and self-play agents +0.88 ± 0.02. Hiding the opponent's paddle from scripted-trained agents at test time leaves their training-opponent score unchanged but raises their held-out score to +0.80 in 14 of 15 agents (Wilcoxon p = 0.0002), and agents trained without ever seeing the paddle score +0.74: the agents had learned a shortcut tied to one opponent. Contrary to our expectations, self-play was more stable across seeds than scripted training and only modestly more expensive; removing ball velocity and sampling self-play opponents from a pool made no difference.

## Introduction

A game-playing agent has to learn against someone. The cheapest choice is a scripted opponent: a few hand-written rules. The alternative is self-play, where the agent plays frozen copies of itself, as in AlphaGo Zero and OpenAI Five. Our question is whether an agent that trains against a single scripted opponent learns the game, or learns that opponent. A learning agent optimizes whatever it is given, so it may succeed by exploiting a fixed opponent's habits, and that failure is invisible if it is only tested against that same opponent.

We study this in a simplified Pong that we wrote ourselves, which lets us control opponents and observations exactly. We test five common expectations, plus a sixth prediction for a follow-up experiment that we recorded before running it:

- H1: scripted-trained agents will exploit their opponent's quirks and generalize worse than self-play agents.
- H2: self-play will be volatile, with large differences between seeds, while scripted training will be stable.
- H3: self-play will be much more expensive, and scripted training cheaper and faster.
- H4: removing the ball's velocity from the observation will make the game much harder to learn.
- H5: sampling self-play opponents from a pool of past snapshots will beat playing only the latest snapshot.
- H6: agents trained without seeing the opponent's paddle will match normal scripted agents on the training opponent and still generalize poorly.

Across 5 seeds per setting, H1 was strongly confirmed, and a masking diagnostic and the H6 follow-up show the cause: scripted-trained agents rely on the opponent's paddle. H6 was half right. H2, H3, H4 and H5 were wrong in our setting. No agent learned to beat an opponent that predicts the ball's landing point.

## Related work

We use Proximal Policy Optimization (Schulman et al., 2017) with Generalized Advantage Estimation (Schulman et al., 2016), following the single-file structure of CleanRL (Huang et al., 2022).

Training against copies of oneself goes back to TD-Gammon (Tesauro, 1995) and underlies AlphaGo Zero (Silver et al., 2017) and OpenAI Five (Berner et al., 2019). Bansal et al. (2018) proposed sampling opponents from a pool of past snapshots to stabilize self-play, which our H5 tests. Fictitious self-play (Heinrich et al., 2015) instead best-responds to the average of past policies.

Lanctot et al. (2017) showed that multi-agent policies can overfit to the specific partners they trained with. Geirhos et al. (2020) describe shortcut learning: networks solving a task through features that are predictive in training but do not transfer. Our diagnostic identifies such a shortcut.

## Methodology

### Environment

We wrote a simplified, state-based Pong in numpy that simulates 32 games in parallel. We chose it over Atari Pong because it is far cheaper (one 2M-step run takes 1.5–2 minutes on a CPU) and because our experiments need to swap opponents and edit the agent's observations directly.

The court is the unit square. The opponent's paddle is at x = 0 and the agent's at x = 1, and each covers 0.2 of the height. The actions up, stay and down move a paddle by +0.04, 0 or −0.04 in y, clipped to the court.

Each step adds the ball's velocity (vx, vy) to its position (x, y). A serve starts at x = 0.5 and a random height in [0.3, 0.7], toward a random side at speed 0.03 and angle θ ∈ [−30°, 30°], so vx = ±0.03·cos θ and vy = 0.03·sin θ. At the top and bottom walls the ball is reflected back (y → 2 − y) and vy changes sign.

When the ball reaches a paddle's side, it is a hit if its height is within 0.1 of the paddle centre. The offset (ball y − paddle y)/0.1 sets the rebound angle up to ±60°, so edge hits give steep shots. The ball speeds up 5% per hit, up to 1.5 times its serve speed, and vx changes sign. A miss ends the point with reward +1 if the opponent missed and −1 if the agent missed. One episode is one point, and a point lasting 600 steps is a draw with reward 0.

The agent observes ball x, y, vx, vy and both paddle heights, scaled to around [−1, 1]. Observations are always from the player's own side (for the left player x → 1 − x, vx → −vx and the paddles swap), so one network can play either side.

### Opponents, agent and training regimes

Each scripted opponent picks a target height and moves toward it, acting on a step only with probability equal to its speed s. Because the ball's vertical speed reaches 0.026 > 0.5 × 0.04, a speed-0.5 opponent can only be beaten by steep, angled shots, so the agent must learn to attack.

| Opponent | Role | Target |
| --- | --- | --- |
| Tracker, s = 0.5 | Training opponent | Ball height while the ball approaches; court centre otherwise |
| Tracker, s = 0.7 | Harder variant | Same, faster |
| Late tracker, s = 0.7 | Held-out | Ball height, only once the ball is in its own half |
| Predictor, s = 0.5 | Held-out | Where the ball will cross its line, including wall bounces |
| Random | Held-out | Random actions |

The policy and value function are separate MLPs (two hidden layers of 64, tanh), trained with PPO and GAE using standard hyperparameters that were not tuned on held-out opponents (Appendix, Table A1). In the baseline the agent always plays the speed-0.5 tracker. In self-play the opponent in each rollout is a frozen copy of the agent: a snapshot is saved every 10 updates (41k steps) into a pool of 20, and the opponent is the newest snapshot with probability 0.5, otherwise a random older one. Only the agent's side produces training data, so both regimes use exactly 2M samples.

### Evaluation protocol and experiments

RL has no fixed dataset, so we split by seeds and opponents. Agents are trained with seeds 0–4, learning curves come from evaluations every 200k steps, and final policies are tested for 1000 points per opponent with seeds unused in training, sampling from the stochastic policy. We report mean ± std over seeds of score = P(win point) − P(lose point), which ranges from −1 to 1, with Welch's t-tests between groups and paired or Wilcoxon tests within agents. Two choices were fixed from pilot runs against the training opponent only: the 5% speed-up, without which many points never ended, and stochastic evaluation. Beyond the regime comparison, we run two controlled experiments (observation content and self-play opponent sampling), a ball-speed robustness test, a test-time masking diagnostic and a follow-up training experiment. All 30 runs took around 45 minutes on two CPU cores.

## Results

### Scripted opponent vs self-play

| Opponent | Scripted-trained | Self-play | p (Welch) |
| --- | --- | --- | --- |
| Tracker 0.5 (scripted agents' training opponent) | +0.69 ± 0.05 | +0.79 ± 0.01 | 0.007 |
| Tracker 0.7 (faster) | +0.30 ± 0.03 | +0.38 ± 0.01 | |
| Late tracker (held-out) | +0.36 ± 0.24 | +0.88 ± 0.02 | 0.008 |
| Predictor (held-out) | −0.13 ± 0.09 | +0.11 ± 0.02 | 0.004 |
| Random (held-out) | +0.91 ± 0.02 | +0.99 ± 0.01 | |

As predicted (H1), self-play generalizes much better. Scripted-trained agents also get worse with more training: against the late tracker they peak at +0.51 after 0.8M steps and fall to +0.34 by 2M, while their training-opponent score stays flat (Figure 1). Self-play is better even against the scripted agents' own opponent, through defence: both win 82–84% of points, but self-play agents lose 4% of points versus 13%. Head to head, self-play agents beat scripted-trained agents by +0.51 on average (Appendix, Figure A2).

[image: fig1_regime_learning.png 100%]

*Figure 1. Score during training (mean ± std over 5 seeds). Scripted-trained agents peak against the late tracker at 0.8M steps and then decline.*

### Diagnostic: hiding the opponent's paddle

We re-tested the same trained agents with the opponent paddle's position in their observation replaced by the court centre; the game is unchanged.

| Agent | vs training opponent: visible → hidden | vs late tracker: visible → hidden |
| --- | --- | --- |
| Scripted-trained, full observation | +0.70 → +0.70 | +0.35 → +0.70 |
| Scripted-trained, position only | +0.76 → +0.76 | −0.20 → +0.85 |
| Scripted-trained, two frames | +0.78 → +0.77 | +0.43 → +0.84 |
| Self-play | +0.81 → +0.80 | +0.88 → +0.86 |

Hiding the paddle costs scripted-trained agents nothing against their training opponent, yet raises their held-out score in 14 of 15 agents, from +0.19 to +0.80 on average (Wilcoxon p = 0.0002; Figure 2). The paddle was not needed to play well. It only looked informative against one opponent, and a new opponent's paddle pushes the policy into unfamiliar states. Self-play agents, which saw many opponents, are unaffected.

[image: fig9_mask_opponent.png 88%]

*Figure 2. Hiding the opponent's paddle at test time. Dots are individual seeds.*

### Controlled experiment: observations

We expected agents without ball velocity to struggle (H4), since one frame does not show the ball's direction. Against the training opponent they did not: position-only agents scored +0.75 ± 0.01 and two-frame agents +0.77 ± 0.03, versus +0.69 ± 0.05 with velocity, after learning somewhat more slowly early on. Following the ball's height may be enough for defence. But position-only agents generalized worst, scoring −0.21 ± 0.58 against the late tracker with seeds ranging from −0.80 to +0.52. With less information on the ball, they leaned harder on the opponent's paddle, as the masking diagnostic shows.

### Controlled experiment: opponent sampling

A pool of 20 past snapshots made no measurable difference compared with always playing the latest one (H5): +0.79 vs +0.78 on the tracker, +0.88 vs +0.87 on the late tracker and +0.11 vs +0.09 on the predictor (all p > 0.25). We saw no strategy cycling; Pong may have no rock-paper-scissors structure for a pool to protect against.

### Stability and compute

Contrary to H2, self-play varied far less across seeds than scripted training. The standard deviation of the final score was 0.013 vs 0.047 on the tracker, 0.016 vs 0.237 on the late tracker and 0.019 vs 0.094 on the predictor (self-play vs scripted), and self-play learning curves were smoother (Figure 1). The changing opponent acted as a varied training signal, not a destabilizing one.

Contrary to H3, self-play was only modestly more expensive. Both regimes use the same 2M samples; self-play only adds a forward pass of the frozen opponent. Wall-clock time per run, including periodic evaluation, was 86 s for scripted training and 93–117 s for self-play, an 8–36% overhead. Scripted training is cheaper, as predicted, but not by much.

### Failure cases and robustness

No agent learned to beat the predictor. Against this opponent, which moves early to where the ball will arrive, 60% (scripted) and 76% (self-play) of points reach the 600-step limit (Figure 3). The agents learned to beat opponents that react late, not to place shots a prepared opponent cannot reach. Self-play agents playing each other also draw 86% of points, so the reward for winning a point becomes rare, which may limit how far self-play can improve here.

At serve speeds from 0.02 to 0.05 (training uses 0.03), both regimes keep losses roughly constant (scripted 13–19%, self-play 4–13%) and self-play stays ahead (Appendix, Figure A1). Scores drop at slow speeds (self-play +0.20 at 0.02), but almost entirely through draws: a slow ball is also easy for the opponent to reach, so this mainly measures the opponent's difficulty.

[image: fig8_outcomes.png 74%]

*Figure 3. How points end, by opponent. Draws are points that reach the 600-step limit.*

### Follow-up: training without the opponent's paddle

To test the shortcut explanation causally, we trained 5 new agents against the scripted tracker with the opponent paddle removed from their observation entirely. Before implementing it we predicted (H6) the same score as normal scripted agents against the training tracker, because the agent does not need to see that paddle to beat it. Against the late tracker we predicted a score closer to scripted (+0.36) than to self-play (+0.88), expecting its delayed, more human-like movement to break the policy again.

| Opponent | Scripted-trained | Opponent paddle never seen | Self-play |
| --- | --- | --- | --- |
| Tracker 0.5 (training opponent) | +0.69 ± 0.05 | +0.69 ± 0.04 | +0.79 ± 0.01 |
| Late tracker (held-out) | +0.36 ± 0.24 | +0.74 ± 0.02 | +0.88 ± 0.02 |

The first prediction was right (p = 0.93): the tracker follows the ball, so its paddle position adds almost nothing the agent needs. The second was wrong: the new agents score +0.74 (p = 0.02 vs scripted), with all five seeds between +0.71 and +0.75 (Figure 4). The late tracker broke scripted agents only through the paddle input. Without it, the opponent's different behaviour is invisible to a policy that simply plays the ball, and that skill transfers. Training without the paddle (+0.74) and hiding it at test time (+0.70) agree, and the seed-to-seed spread of normal scripted agents (std 0.24 vs 0.02) reflects how much each seed relied on it. Self-play remains better, mainly in defence (4% vs 11% of points lost): many improving opponents teach more than avoiding one shortcut.

[image: fig10_noopp.png 72%]

*Figure 4. Agents trained without the opponent's paddle (green) vs normal scripted-trained agents and self-play. Dots are seeds.*

## Discussion

### Hypotheses revisited

| Hypothesis | Outcome | Evidence |
| --- | --- | --- |
| H1: scripted agents generalize worse | Confirmed, as predicted | +0.36 vs +0.88 held-out; +0.51 head to head |
| H2: self-play volatile, scripted stable | Wrong | Self-play std 0.016 vs 0.237 (held-out) |
| H3: self-play much more expensive | Mostly wrong | Same samples; 8–36% more time (scripted cheaper, as predicted, but modestly) |
| H4: no velocity makes learning much harder | Wrong | Equal or better on training opponent; worse generalization |
| H5: opponent pool beats latest-only | Wrong | No difference (all p > 0.25) |
| H6: no paddle: same on training opponent, still poor held-out | Half right | +0.69 as predicted; +0.74 held-out, not predicted |

### Scripted opponents vs self-play

A scripted opponent follows fixed rules and stays at one difficulty; a self-play opponent improves with the agent, acting as an automatic curriculum. Our results show the main cost of a fixed opponent: it offers a way to succeed without learning the game. Any script has regularities, and an RL agent will exploit them because that is what it is optimized to do; here it learned to read one opponent's paddle. Self-play removes the shortcut because no single opponent behaviour lasts long enough to exploit. The usual objections, instability and cost, did not hold in our game, though we expect instability and strategy cycling to matter in games with richer strategy spaces such as StarCraft.

Scripted opponents remain useful for starting in sparse-reward games, where two untrained agents may never score against each other, for debugging (we used the tracker this way in pilot runs), and for building opponents with a chosen difficulty or human-like style. A common practical recipe, which we did not test, combines them: learn the basics against scripts, switch to self-play, and keep some scripted games so simple strategies are not forgotten.

### Limitations

Our Pong is simplified and state-based, so the findings may not transfer to Atari Pong or richer games, and with 5 seeds some per-variant tests are underpowered. The scripted regime used one training opponent; a mixture of scripted opponents might generalize much better. Removing the opponent's paddle helps against our held-out opponents, but real games may require watching the opponent, for example to aim away from them, so it is a diagnostic rather than a recipe. Timings include evaluation and were measured with two runs sharing two cores, so they are approximate.

### Lessons

Test against opponents you did not train on: against their own opponent, scripted agents looked nearly as good as self-play. Intervene rather than only measure: scores showed that scripted agents fail, and hiding one input showed why. Report results across seeds: a single scripted seed could have scored anywhere from +0.08 to +0.64 held-out. Finally, common intuitions can fail: four of our five expectations did not hold here.

## Acknowledgments

Our PPO implementation follows the structure of CleanRL's single-file ppo.py (Huang et al., 2022). The environment, opponents, self-play scheme and evaluation were written for this project. The code, the experiments and a first draft of this report were produced with the help of an AI assistant (Claude, Anthropic). We reviewed the code, re-ran the analysis and are responsible for the results.

## References

<div class="refs" markdown="1">

Bansal, T., Pachocki, J., Sidor, S., Sutskever, I., Mordatch, I. (2018). Emergent Complexity via Multi-Agent Competition. ICLR.

Berner, C., et al. (2019). Dota 2 with Large Scale Deep Reinforcement Learning. arXiv:1912.06680.

Geirhos, R., et al. (2020). Shortcut learning in deep neural networks. Nature Machine Intelligence, 2, 665–673.

Heinrich, J., Lanctot, M., Silver, D. (2015). Fictitious Self-Play in Extensive-Form Games. ICML.

Huang, S., et al. (2022). CleanRL: High-quality Single-file Implementations of Deep Reinforcement Learning Algorithms. JMLR, 23(274).

Lanctot, M., et al. (2017). A Unified Game-Theoretic Approach to Multiagent Reinforcement Learning. NeurIPS.

Schulman, J., Moritz, P., Levine, S., Jordan, M., Abbeel, P. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. ICLR.

Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347.

Silver, D., et al. (2017). Mastering the game of Go without human knowledge. Nature, 550, 354–359.

Tesauro, G. (1995). Temporal Difference Learning and TD-Gammon. Communications of the ACM, 38(3), 58–68.

</div>

<div class="pagebreak"></div>

## Appendix

Table A1. PPO hyperparameters, identical for every run.

| Hyperparameter | Value | Hyperparameter | Value |
| --- | --- | --- | --- |
| Environment steps | 2,000,000 | Parallel games × rollout length | 32 × 128 |
| Learning rate | 2.5e-4, linearly annealed | Discount γ / GAE λ | 0.99 / 0.95 |
| PPO clip ε | 0.2 | Epochs × minibatches | 4 × 4 |
| Entropy / value coefficient | 0.01 / 0.5 | Max gradient norm | 0.5 |

[image: fig5_ball_speed.png 55%]

*Figure A1. Score against the tracker at different ball serve speeds (training speed 0.03), mean ± std over 5 seeds.*

[image: fig6_crossplay.png 50%]

*Figure A2. Cross-play between all ten agents: score of the row agent (right paddle) against the column agent (left paddle), 400 points per pair. scr = scripted-trained, sp = self-play.*

All code, trained models, saved results, an executed analysis notebook and gameplay videos are in the GitHub repository. Running scripts/run_experiments.py, scripts/evaluate_all.py and scripts/make_plots.py regenerates every number and figure in this report.
