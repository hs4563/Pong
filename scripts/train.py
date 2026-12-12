"""Train a single agent from the command line. Any Config field can be set.

Examples:
    python scripts/train.py --opponent tracker:0.5 --total_steps 2000000 --out results/my_run
    python scripts/train.py --opponent selfplay --seed 3
    python scripts/train.py --obs_mode pos
"""
import argparse
import json
import os
import sys
from dataclasses import asdict, fields

import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from pong_rl.ppo import Config, train  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    for f in fields(Config):
        if f.type in (tuple, "tuple"):
            ap.add_argument(f"--{f.name}", nargs="+", default=None)
        elif f.type in (bool, "bool"):
            ap.add_argument(f"--{f.name}", type=lambda s: s.lower() in ("1", "true", "yes"), default=None)
        else:
            t = {"int": int, "float": float, "str": str}.get(f.type if isinstance(f.type, str) else f.type.__name__, str)
            ap.add_argument(f"--{f.name}", type=t, default=None)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "single_run"))
    a = vars(ap.parse_args())
    out = a.pop("out")
    cfg = Config(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in a.items() if v is not None})
    os.makedirs(out, exist_ok=True)
    json.dump(asdict(cfg), open(os.path.join(out, "config.json"), "w"), indent=2)
    agent, hist = train(cfg)
    pd.DataFrame(hist).to_csv(os.path.join(out, "history.csv"), index=False)
    torch.save(agent.state_dict(), os.path.join(out, "model.pt"))
    print("saved to", out)


if __name__ == "__main__":
    main()
