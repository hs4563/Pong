"""Final evaluation of every trained run. Writes three CSVs to results/:

final_eval.csv : every run vs the opponent suite (training + held-out
                 opponents) at the training ball speed.
speed_eval.csv : "regime" runs vs the training opponent at different ball
                 serve speeds (robustness / distribution shift).
mask_eval.csv  : observation-ablation runs vs the opponent suite with and
                 without the opponent paddle hidden from the agent.
crossplay.csv  : round robin between all "regime" agents (scripted-trained
                 vs self-play-trained), agent on the right vs agent on the left.

All evaluation uses fresh seeds that differ from the training seeds.
"""
import glob
import json
import os
import sys
from multiprocessing import Pool

import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pong_rl.agent import Agent  # noqa: E402
from pong_rl.env import OBS_DIMS  # noqa: E402
from pong_rl.evaluate import evaluate  # noqa: E402
from pong_rl.opponents import make_scripted, PolicyOpponent  # noqa: E402
from pong_rl.ppo import Config, env_kwargs  # noqa: E402

RES = os.path.join(ROOT, "results")
SUITE = ["tracker:0.5",     # training opponent of the scripted regime
         "tracker:0.7",     # same strategy, faster (harder)
         "late:0.7",        # held-out: reacts only in its own half
         "predictor:0.5",   # held-out: predicts the intercept point
         "random"]          # held-out: random actions
SPEEDS = [0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05]
N_POINTS = 1000


def load(run_dir):
    cfg = Config(**{k: (tuple(v) if isinstance(v, list) else v)
                    for k, v in json.load(open(os.path.join(run_dir, "config.json"))).items()})
    agent = Agent(OBS_DIMS[cfg.obs_mode], hidden=cfg.hidden)
    agent.load_state_dict(torch.load(os.path.join(run_dir, "model.pt")))
    agent.eval()
    return cfg, agent


def meta(run_dir):
    exp, variant, seed = os.path.basename(run_dir).split("__")
    return {"run": os.path.basename(run_dir), "exp": exp, "variant": variant,
            "seed": int(seed[1:])}


def eval_suite(run_dir):
    torch.set_num_threads(1)
    cfg, agent = load(run_dir)
    rows = []
    for opp in SUITE:
        r = evaluate(agent, make_scripted(opp, seed=2024), N_POINTS, env_kwargs(cfg), seed=777)
        rows.append({**meta(run_dir), "opponent": opp, **r})
    return rows


def eval_speed(run_dir):
    torch.set_num_threads(1)
    cfg, agent = load(run_dir)
    rows = []
    for s in SPEEDS:
        kw = dict(env_kwargs(cfg), ball_speed=s)
        r = evaluate(agent, make_scripted("tracker:0.5", seed=2024), N_POINTS, kw, seed=778)
        rows.append({**meta(run_dir), "ball_speed": s, **r})
    return rows


def eval_mask(run_dir):
    torch.set_num_threads(1)
    cfg, agent = load(run_dir)
    rows = []
    for opp in ["tracker:0.5", "late:0.7", "random"]:
        for mask in [False, True]:
            r = evaluate(agent, make_scripted(opp, seed=2024), N_POINTS, env_kwargs(cfg),
                         seed=780, mask_opponent=mask)
            rows.append({**meta(run_dir), "obs_mode": cfg.obs_mode, "opponent": opp,
                         "masked": mask, **r})
    return rows


def eval_pair(pair):
    torch.set_num_threads(1)
    a_dir, b_dir = pair
    cfg, a = load(a_dir)
    _, b = load(b_dir)
    r = evaluate(a, PolicyOpponent(b), 400, env_kwargs(cfg), seed=779)
    return {"right": os.path.basename(a_dir), "left": os.path.basename(b_dir), **r}


def main(workers=2, only=None):
    runs = sorted(d for d in glob.glob(os.path.join(RES, "runs", "*"))
                  if os.path.exists(os.path.join(d, "model.pt")))
    regime = [d for d in runs if os.path.basename(d).startswith("regime__")]
    print(f"{len(runs)} runs, {len(regime)} regime runs")
    obs_runs = [d for d in runs if os.path.basename(d).startswith(("obs__", "regime__"))]
    with Pool(workers) as p:
        if only in (None, "mask"):
            rows = [r for rs in p.map(eval_mask, obs_runs) for r in rs]
            pd.DataFrame(rows).to_csv(os.path.join(RES, "mask_eval.csv"), index=False)
            print("mask_eval.csv written")
        if only == "mask":
            return
        rows = [r for rs in p.map(eval_suite, runs) for r in rs]
        pd.DataFrame(rows).to_csv(os.path.join(RES, "final_eval.csv"), index=False)
        print("final_eval.csv written")
        rows = [r for rs in p.map(eval_speed, regime) for r in rs]
        pd.DataFrame(rows).to_csv(os.path.join(RES, "speed_eval.csv"), index=False)
        print("speed_eval.csv written")
        pairs = [(a, b) for a in regime for b in regime if a != b]
        pd.DataFrame(p.map(eval_pair, pairs)).to_csv(os.path.join(RES, "crossplay.csv"), index=False)
        print("crossplay.csv written")


if __name__ == "__main__":
    main(only=sys.argv[1] if len(sys.argv) > 1 else None)
