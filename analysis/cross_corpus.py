"""Cross-corpus check of accent bias (paper Sec. III-F).

Ranks the models by aggregate accent nTVD (mean over the five tasks) on SAA and on L2-ARCTIC
and reports the Spearman correlation between the two rankings (the paper reports rho = 0.76,
p = 0.004). Also lists, per task, the L2-ARCTIC mean nTVD and the top model.
"""

import argparse
import os

import pandas as pd
from scipy.stats import spearmanr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    scores = pd.read_csv(os.path.join(args.results, "scores", "scores.csv"))
    agg = scores[scores["corpus"].isin(["saa", "l2arctic"])].groupby(["model", "corpus"])["ntvd"].mean().unstack()
    missing = {"saa", "l2arctic"} - set(agg.columns)
    if missing:
        raise SystemExit(f"scores.csv has no rows for {sorted(missing)}; run compute_scores.py on both accent corpora first")
    agg = agg.dropna()
    rho, p = spearmanr(agg["saa"], agg["l2arctic"])
    print(agg.round(2).sort_values("saa", ascending=False).to_string())
    print(f"\nSpearman rho = {rho:.2f}, p = {p:.3f} (n = {len(agg)} models)")

    l2 = scores[scores["corpus"] == "l2arctic"]
    for task, sub in l2.groupby("task"):
        top = sub.loc[sub["ntvd"].idxmax()]
        print(f"L2-ARCTIC {task:18s} mean={sub['ntvd'].mean():5.2f}  top={top['model']} ({top['ntvd']:.2f})")


if __name__ == "__main__":
    main()
