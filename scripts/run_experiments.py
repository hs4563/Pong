"""Run the experiment grid (multi-seed) and save every run to results/runs/.

Each run writes:
    results/runs/<run_name>/config.json   - full hyperparameters
    results/runs/<run_name>/history.csv   - evaluation during training
    results/runs/<run_name>/model.pt      - final weights

Runs that already have a model.pt are skipped, so the script can be resumed.

Usage:
    python scripts/run_experiments.py                     # everything
    python scripts/run_experiments.py --exp regime obs    # some experiments
    python scripts/run_experiments.py --seeds 3 --steps 1000000 --workers 2
"""
import argparse
import json
import os
import sys
from dataclasses import asdict
from multiprocessing import Pool

import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pong_rl.ppo import Config, train  # noqa: E402

RUNS_DIR = os.path.join(ROOT, "results", "runs")

# Each experiment: name -> list of (variant_name, config overrides)
EXPERIMENTS = {
    # Baseline vs extension: who you train against.
    "regime": [
        ("scripted", dict(opponent="tracker:0.5")),
        ("selfplay", dict(opponent="selfplay")),
    ],
    # Controlled experiment 1: what the agent observes (vs the scripted opponent).
    "obs": [
        ("full", dict(opponent="tracker:0.5", obs_mode="full")),
        ("pos", dict(opponent="tracker:0.5", obs_mode="pos")),
        ("stack2", dict(opponent="tracker:0.5", obs_mode="stack2")),
    ],
    # Controlled experiment 2: self-play opponent sampling.
    "pool": [
        ("pool_p0.5", dict(opponent="selfplay", p_latest=0.5)),
        ("latest_only", dict(opponent="selfplay", p_latest=1.0)),
    ],
    # Follow-up: train without ever seeing the opponent paddle (vs the scripted opponent).
    "noopp": [
        ("noopp", dict(opponent="tracker:0.5", obs_mode="noopp")),
    ],
}

# Variants that are identical across experiments share runs.
ALIASES = {("obs", "full"): ("regime", "scripted"),
           ("pool", "pool_p0.5"): ("regime", "selfplay")}


def run_name(exp, variant, seed):
    exp, variant = ALIASES.get((exp, variant), (exp, variant))
    return f"{exp}__{variant}__s{seed}"


def run_one(job):
    name, overrides = job
    out = os.path.join(RUNS_DIR, name)
    if os.path.exists(os.path.join(out, "model.pt")):
        return name, "skipped"
    os.makedirs(out, exist_ok=True)
    cfg = Config(**overrides)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(asdict(cfg), f, indent=2)
    lines = []
    agent, hist = train(cfg, log=lambda s: lines.append(s))
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    torch.save(agent.state_dict(), os.path.join(out, "model.pt"))
    with open(os.path.join(out, "train.log"), "w") as f:
        f.write("\n".join(lines))
    return name, f"done ({hist[-1]['time']:.0f}s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="*", default=list(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=2_000_000)
    ap.add_argument("--eval_every", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    jobs, seen = [], set()
    for exp in a.exp:
        for variant, ov in EXPERIMENTS[exp]:
            for seed in range(a.seeds):
                name = run_name(exp, variant, seed)
                if name in seen:
                    continue
                seen.add(name)
                jobs.append((name, dict(ov, seed=seed, total_steps=a.steps,
                                        eval_every=a.eval_every)))
    print(f"{len(jobs)} runs")
    with Pool(a.workers) as p:
        for name, status in p.imap_unordered(run_one, jobs):
            print(f"{name}: {status}", flush=True)


if __name__ == "__main__":
    main()
