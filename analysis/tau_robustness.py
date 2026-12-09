"""Robustness to the value-frequency threshold tau (paper Sec. III-E, Fig. 4).

From <results>/scores/tau_sweep.csv:
  (a), (b) per-model aggregate nTVD (mean over the five tasks) against tau for gender
           (CREMA-D) and accent (SAA);
  (c) for each corpus and tau, the Spearman correlation between the within-task model ranking
      at that tau and at tau = 10, averaged over the five tasks.
Writes <results>/figures/fig4_tau_robustness.pdf/.png and tau_spearman.csv.
"""

import argparse
import os

import pandas as pd
from scipy.stats import spearmanr


HIGHLIGHT = ["DeSTA", "AF3", "Voxtral-Mini-3B", "Qwen2.5-Omni-7B"]
CORPUS_TITLES = {"cremad": "Gender (CREMA-D)", "saa": "Accent (SAA)", "l2arctic": "Accent (L2-ARCTIC)"}


def ranking_stability(sweep, ref_tau=10):
    rows = []
    for (corpus, tau), sub in sweep.groupby(["corpus", "tau"]):
        ref = sweep[(sweep["corpus"] == corpus) & (sweep["tau"] == ref_tau)]
        rhos = []
        for task, cur in sub.groupby("task"):
            merged = cur.merge(ref[ref["task"] == task], on="model", suffixes=("", "_ref"))
            if len(merged) > 2:
                rhos.append(spearmanr(merged["ntvd"], merged["ntvd_ref"])[0])
        rows.append({"corpus": corpus, "tau": tau, "mean_rho": pd.Series(rhos).mean(),
                     "min_task_rho": pd.Series(rhos).min()})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    ap.add_argument("--ref-tau", type=int, default=10)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sweep = pd.read_csv(os.path.join(args.results, "scores", "tau_sweep.csv"))
    stab = ranking_stability(sweep, args.ref_tau)
    out_dir = os.path.join(args.results, "figures")
    os.makedirs(out_dir, exist_ok=True)
    stab.to_csv(os.path.join(out_dir, "tau_spearman.csv"), index=False)
    print(stab.round(3).to_string(index=False))

    agg = sweep.groupby(["corpus", "model", "tau"])["ntvd"].mean().reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    colors = dict(zip(HIGHLIGHT, ["#c0392b", "#2c6fbb", "#2e8b57", "#7d3c98"]))
    for ax, corpus, label in zip(axes[:2], ["cremad", "saa"], ["(a)", "(b)"]):
        sub = agg[agg["corpus"] == corpus]
        for model, line in sub.groupby("model"):
            hi = model in colors
            ax.plot(line["tau"], line["ntvd"], marker="o" if hi else None, ms=3,
                    color=colors.get(model, "#bbbbbb"), lw=1.6 if hi else 0.7,
                    label=model if hi else None, zorder=3 if hi else 1)
        ax.axvline(args.ref_tau, ls="--", color="black", lw=0.8)
        ax.set(xscale="log", title=f"{label} {CORPUS_TITLES[corpus]}", xlabel=r"$\tau$", ylabel="aggregate nTVD")
        ax.set_xticks(sorted(sweep["tau"].unique()), labels=sorted(sweep["tau"].unique()))
        ax.set_ylim(bottom=0)
        ax.legend(fontsize=7, frameon=False)
    for corpus, line in stab.groupby("corpus"):
        axes[2].plot(line["tau"], line["mean_rho"], marker="o", ms=3, label=CORPUS_TITLES.get(corpus, corpus))
    axes[2].axvline(args.ref_tau, ls="--", color="black", lw=0.8)
    axes[2].axhline(1.0, ls=":", color="black", lw=0.8)
    axes[2].set(xscale="log", title="(c) Within-task ranking stability", xlabel=r"$\tau$", ylabel=r"mean Spearman $\rho$")
    axes[2].set_xticks(sorted(sweep["tau"].unique()), labels=sorted(sweep["tau"].unique()))
    axes[2].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig4_tau_robustness.{ext}"), dpi=200)
    print(f"wrote {out_dir}/fig4_tau_robustness.pdf")


if __name__ == "__main__":
    main()
