"""Make every figure in figures/ and a results table in results/summary.md
from the saved CSVs in results/. Run after run_experiments.py and evaluate_all.py.
"""
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

# Colour-blind-validated categorical palette (fixed order, never cycled)
C1, C2, C3 = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})

LABELS = {"scripted": "Scripted opponent", "selfplay": "Self-play (pool)",
          "full": "Position + velocity", "pos": "Position only",
          "stack2": "Position, 2 frames",
          "latest_only": "Self-play (latest only)",
          "noopp": "Scripted, opponent paddle never seen"}
OPP_LABELS = {"tracker:0.5": "Tracker 0.5\n(train opp.)", "tracker:0.7": "Tracker 0.7\n(faster)",
              "late:0.7": "Late tracker\n(held-out)", "predictor:0.5": "Predictor\n(held-out)",
              "random": "Random\n(held-out)"}


def histories(prefix):
    """Concatenate history.csv of all runs whose name starts with prefix."""
    out = [pd.DataFrame(columns=["step", "variant", "seed"])]
    for d in sorted(glob.glob(os.path.join(RES, "runs", prefix + "*"))):
        f = os.path.join(d, "history.csv")
        if os.path.exists(f):
            h = pd.read_csv(f)
            exp, var, seed = os.path.basename(d).split("__")
            h["variant"], h["seed"] = var, int(seed[1:])
            out.append(h)
    return pd.concat(out, ignore_index=True)


def curve(ax, h, col, color, label):
    if h.empty or col not in h:  # experiment not run (yet): skip this line
        return
    g = h.groupby("step")[col]
    m, s, n = g.mean(), g.std().fillna(0), g.count()
    x = m.index / 1e6
    ax.plot(x, m.values, color=color, label=f"{label} (n={n.max()})")
    ax.fill_between(x, (m - s).values, (m + s).values, color=color, alpha=0.18, lw=0)


def fig_learning(groups, cols, titles, fname, suptitle):
    fig, axes = plt.subplots(1, len(cols), figsize=(4.0 * len(cols), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, col, title in zip(axes, cols, titles):
        for (h, color, label) in groups:
            curve(ax, h, col, color, label)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("Environment steps (millions)")
        ax.set_ylim(-1.02, 1.02)
    axes[0].set_ylabel("Score = P(win) − P(lose)")
    if axes[0].get_lines():
        axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(suptitle, fontsize=11, color=INK, y=1.04)
    fig.savefig(os.path.join(FIG, fname))
    plt.close(fig)


def bars(df, variants, colors, metric, fname, title, ylabel):
    opps = list(OPP_LABELS)
    fig, ax = plt.subplots(figsize=(8, 3.4))
    w = 0.8 / len(variants)
    for i, (v, c) in enumerate(zip(variants, colors)):
        d = df[df.variant == v]
        g = d.groupby("opponent")[metric]
        m = g.mean().reindex(opps); s = g.std().reindex(opps)
        x = np.arange(len(opps)) + (i - (len(variants) - 1) / 2) * w
        ax.bar(x, m.values, w * 0.9, yerr=s.values, color=c, label=LABELS[v],
               error_kw=dict(ecolor=INK2, lw=1, capsize=2))
        for j, o in enumerate(opps):  # individual seeds
            ys = d[d.opponent == o][metric].values
            ax.scatter(np.full(len(ys), x[j]), ys, s=8, color=INK, zorder=3, lw=0)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(np.arange(len(opps)))
    ax.set_xticklabels([OPP_LABELS[o] for o in opps], fontsize=8)
    ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
    ax.set_ylabel(ylabel); ax.set_title(title, fontsize=11, color=INK)
    ax.legend(fontsize=8, loc="lower left")
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def outcome_breakdown(df, variants, fname):
    """Stacked win / draw / loss bars: shows HOW agents fail."""
    opps = list(OPP_LABELS)
    fig, axes = plt.subplots(1, len(variants), figsize=(4.2 * len(variants), 3.2), sharey=True)
    for ax, v in zip(np.atleast_1d(axes), variants):
        d = df[df.variant == v].groupby("opponent")[["win_rate", "draw_rate", "loss_rate"]].mean().reindex(opps)
        x = np.arange(len(opps)); bottom = np.zeros(len(opps))
        ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
        for col, c, lab in [("win_rate", C3, "Win"), ("draw_rate", "#b3b3b3", "Draw (600-step rally)"),
                            ("loss_rate", "#6a4ce2", "Loss")]:
            ax.bar(x, d[col].values, 0.7, bottom=bottom, color=c, label=lab,
                   edgecolor="white", linewidth=1)
            bottom += d[col].values
        ax.set_xticks(x); ax.set_xticklabels([OPP_LABELS[o] for o in opps], fontsize=7)
        ax.set_title(LABELS[v], fontsize=10, color=INK); ax.set_ylim(0, 1)
    np.atleast_1d(axes)[0].set_ylabel("Fraction of points")
    np.atleast_1d(axes)[-1].legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 1.25), ncol=3)
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


def fig_speed(sp):
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for v, c in [("scripted", C1), ("selfplay", C2)]:
        g = sp[sp.variant == v].groupby("ball_speed")["score"]
        m, s = g.mean(), g.std()
        ax.plot(m.index, m.values, "-o", color=c, ms=5, label=LABELS[v])
        ax.fill_between(m.index, m - s, m + s, color=c, alpha=0.18, lw=0)
    ax.axvline(0.03, color=INK2, ls="--", lw=1)
    ax.text(0.0305, -0.25, "training speed", color=INK2, fontsize=8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("Ball serve speed at test time"); ax.set_ylabel("Score vs Tracker 0.5")
    ax.set_ylim(-1.02, 1.02); ax.legend(fontsize=8, loc="lower left")
    ax.set_title("Robustness to ball speed", fontsize=11, color=INK)
    fig.savefig(os.path.join(FIG, "fig5_ball_speed.png")); plt.close(fig)


def fig_crossplay(cp):
    names = sorted(set(cp.right))
    M = pd.DataFrame(np.nan, index=names, columns=names)
    for _, r in cp.iterrows():
        M.loc[r.right, r.left] = r.score
    short = [n.split("__")[1].replace("scripted", "scr").replace("selfplay", "sp")
             + n.split("__")[2][1:] for n in names]
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(M.values, cmap="RdBu", vmin=-1, vmax=1)  # diverging, grey-white midpoint
    ax.set_xticks(range(len(names))); ax.set_xticklabels(short, rotation=90, fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(short, fontsize=8)
    ax.set_xlabel("Opponent (left paddle)"); ax.set_ylabel("Agent (right paddle)")
    ax.grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            if not np.isnan(M.values[i, j]):
                ax.text(j, i, f"{M.values[i, j]:+.1f}", ha="center", va="center", fontsize=6,
                        color=INK if abs(M.values[i, j]) < 0.6 else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Score of row agent")
    ax.set_title("Cross-play: scr = scripted-trained, sp = self-play", fontsize=10, color=INK)
    fig.savefig(os.path.join(FIG, "fig6_crossplay.png")); plt.close(fig)


def fig_mask(mk):
    """Diagnostic: hide the opponent paddle from the agent's observation."""
    variants = ["scripted", "pos", "stack2", "selfplay"]
    names = {"scripted": "Scripted\npos + vel", "pos": "Scripted\npos only",
             "stack2": "Scripted\n2 frames", "selfplay": "Self-play\npos + vel"}
    opps = [("tracker:0.5", "vs Tracker 0.5 (training opp.)"), ("late:0.7", "vs Late tracker (held-out)")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for ax, (opp, title) in zip(axes, opps):
        x = np.arange(len(variants)); w = 0.38
        for k, (masked, c, lab) in enumerate([(False, C1, "Opponent paddle visible"),
                                               (True, C3, "Opponent paddle hidden")]):
            d = mk[(mk.opponent == opp) & (mk.masked == masked)]
            g = d.groupby("variant").score
            m, s = g.mean().reindex(variants), g.std().reindex(variants)
            xs = x + (k - 0.5) * w
            ax.bar(xs, m.values, w * 0.92, yerr=s.values, color=c, label=lab,
                   error_kw=dict(ecolor=INK2, lw=1, capsize=2))
            for j, v in enumerate(variants):
                ys = d[d.variant == v].score.values
                ax.scatter(np.full(len(ys), xs[j]), ys, s=8, color=INK, zorder=3, lw=0)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.grid(axis="x", visible=False); ax.set_axisbelow(True)
        ax.set_xticks(x); ax.set_xticklabels([names[v] for v in variants], fontsize=7.5)
        ax.set_title(title, fontsize=10, color=INK); ax.set_ylim(-1.05, 1.05)
    axes[0].set_ylabel("Score"); axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Diagnostic: hiding the opponent's paddle from the agent at test time",
                 fontsize=11, color=INK, y=1.03)
    fig.savefig(os.path.join(FIG, "fig9_mask_opponent.png")); plt.close(fig)


def fmt(m, s):
    return f"{m:+.2f} ± {s:.2f}"


def summary(fe, sp, cp, mk):
    lines = ["# Results summary", "",
             "Score = P(win point) − P(lose point), mean ± std over seeds "
             "(1000 evaluation points per run per opponent).", ""]
    opps = list(OPP_LABELS)
    for exp in ["regime", "obs", "pool", "noopp"]:
        d = fe[fe.exp_group == exp]
        if d.empty:
            continue
        lines += [f"## {exp}", "", "| variant | n | " + " | ".join(o for o in opps) + " |",
                  "|---|---|" + "---|" * len(opps)]
        for v in d.variant.unique():
            dv = d[d.variant == v]
            cells = [fmt(dv[dv.opponent == o].score.mean(), dv[dv.opponent == o].score.std())
                     for o in opps]
            lines.append(f"| {v} | {dv.seed.nunique()} | " + " | ".join(cells) + " |")
        lines.append("")
    if not cp.empty:
        cp = cp.copy()
        cp["r"] = cp.right.str.split("__").str[1]; cp["l"] = cp.left.str.split("__").str[1]
        lines += ["## crossplay (mean score of row agent)", "", "| agent \\ opponent | scripted | selfplay |",
                  "|---|---|---|"]
        for r in ["scripted", "selfplay"]:
            cells = [f"{cp[(cp.r == r) & (cp.l == l)].score.mean():+.2f}" for l in ["scripted", "selfplay"]]
            lines.append(f"| {r} | " + " | ".join(cells) + " |")
        lines.append("")
    if not sp.empty:
        lines += ["## ball speed (score vs tracker:0.5)", "",
                  "| variant | " + " | ".join(str(s) for s in sorted(sp.ball_speed.unique())) + " |",
                  "|---|" + "---|" * sp.ball_speed.nunique()]
        for v in ["scripted", "selfplay"]:
            g = sp[sp.variant == v].groupby("ball_speed").score
            lines.append(f"| {v} | " + " | ".join(fmt(m, s) for m, s in zip(g.mean(), g.std())) + " |")
    lines += ["", "## opponent-paddle masking (score; visible -> hidden)", "",
              "| variant | tracker:0.5 | late:0.7 | random |", "|---|---|---|---|"]
    for v in ["scripted", "pos", "stack2", "selfplay"]:
        cells = []
        for o in ["tracker:0.5", "late:0.7", "random"]:
            a = mk[(mk.variant == v) & (mk.opponent == o) & ~mk.masked].score
            b = mk[(mk.variant == v) & (mk.opponent == o) & mk.masked].score
            cells.append(f"{fmt(a.mean(), a.std())} -> {fmt(b.mean(), b.std())}")
        lines.append(f"| {v} | " + " | ".join(cells) + " |")
    open(os.path.join(RES, "summary.md"), "w").write("\n".join(lines) + "\n")


def main():
    # ---- learning curves
    reg = histories("regime__")
    sc, sp_h = reg[reg.variant == "scripted"], reg[reg.variant == "selfplay"]
    fig_learning([(sc, C1, LABELS["scripted"]), (sp_h, C2, LABELS["selfplay"])],
                 ["score_tracker:0.5", "score_late:0.7", "score_predictor:0.5"],
                 ["vs Tracker 0.5 (training opp.)", "vs Late tracker (held-out)",
                  "vs Predictor (held-out)"],
                 "fig1_regime_learning.png", "Training regime: scripted opponent vs self-play")
    obs = histories("obs__")
    fig_learning([(sc, C1, LABELS["full"]), (obs[obs.variant == "pos"], C2, LABELS["pos"]),
                  (obs[obs.variant == "stack2"], C3, LABELS["stack2"])],
                 ["score_tracker:0.5"], ["vs Tracker 0.5 (training opp.)"],
                 "fig3_obs_learning.png", "What the agent observes")
    pool = histories("pool__")
    fig_learning([(sp_h, C2, LABELS["selfplay"]), (pool[pool.variant == "latest_only"], C3, LABELS["latest_only"])],
                 ["score_tracker:0.5", "score_late:0.7", "score_predictor:0.5"],
                 ["vs Tracker 0.5", "vs Late tracker", "vs Predictor"],
                 "fig7_pool_learning.png", "Self-play opponent sampling")

    # ---- final evaluation
    fe_path = os.path.join(RES, "final_eval.csv")
    if not os.path.exists(fe_path):
        print("no final_eval.csv yet; run scripts/evaluate_all.py"); return
    fe = pd.read_csv(fe_path)
    fe["exp_group"] = fe.exp
    # shared runs: regime/scripted is also obs/full, regime/selfplay is also pool/pool_p0.5
    extra = []
    for src, dst, var in [("scripted", "obs", "full"), ("selfplay", "pool", "pool_p0.5")]:
        e = fe[(fe.exp == "regime") & (fe.variant == src)].copy()
        e["exp_group"], e["variant"] = dst, var
        extra.append(e)
    fe = pd.concat([fe] + extra)
    LABELS["pool_p0.5"] = LABELS["selfplay"]
    reg_fe = fe[fe.exp_group == "regime"]
    bars(reg_fe, ["scripted", "selfplay"], [C1, C2], "score", "fig2_generalization.png",
         "Generalization to opponents (final policies)", "Score")
    outcome_breakdown(reg_fe, ["scripted", "selfplay"], "fig8_outcomes.png")
    bars(fe[fe.exp_group == "obs"], ["full", "pos", "stack2"], [C1, C2, C3], "score",
         "fig4_obs_final.png", "Observation ablation (final policies)", "Score")
    bars(fe[fe.exp_group == "pool"], ["pool_p0.5", "latest_only"], [C2, C3], "score",
         "fig7b_pool_final.png", "Self-play sampling (final policies)", "Score")
    if (fe.exp_group == "noopp").any():
        bars(fe[fe.exp_group.isin(["regime", "noopp"])], ["scripted", "noopp", "selfplay"], [C1, C3, C2],
             "score", "fig10_noopp.png", "Training without seeing the opponent's paddle", "Score")
    sp = pd.read_csv(os.path.join(RES, "speed_eval.csv"))
    fig_speed(sp)
    cp = pd.read_csv(os.path.join(RES, "crossplay.csv"))
    fig_crossplay(cp)
    mk = pd.read_csv(os.path.join(RES, "mask_eval.csv"))
    fig_mask(mk)
    summary(fe, sp, cp, mk)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
