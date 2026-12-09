"""Apply Benjamini-Hochberg FDR and build Table II (CREMA-D + SAA) and Table III (L2-ARCTIC).

FDR families follow the paper: Table II corrects the 120 tests of {CREMA-D, SAA} x 12 models
x 5 tasks together; Table III corrects its 60 cells separately. Markers: * q < 0.05, ** q < 0.01.
Also prints the largest refusal-rate nTVD (the paper reports that it never exceeds 6.6).

Writes <results>/tables/: scores_with_q.csv, table2a_gender_cremad.tex, table2b_accent_saa.tex,
table3_l2arctic.tex and a CSV for each table.
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.model_names import MODEL_ORDER  # noqa: E402
from common.stats import benjamini_hochberg  # noqa: E402
from configs.tasks import TASK_ORDER, TASK_SHORT_NAMES  # noqa: E402

FAMILIES = {"table2": ["cremad", "saa"], "table3": ["l2arctic"]}
TABLES = [("table2a_gender_cremad", "cremad"), ("table2b_accent_saa", "saa"), ("table3_l2arctic", "l2arctic")]


def marker(q):
    return "$^{**}$" if q < 0.01 else "$^{*}$" if q < 0.05 else ""


def latex_table(df):
    """Tabular body in the paper's style: red = column max, blue = column min, Mean row."""
    piv = df.pivot(index="model", columns="task", values="ntvd")
    qs = df.pivot(index="model", columns="task", values="q_value")
    rows = [m for m in MODEL_ORDER if m in piv.index] + [m for m in piv.index if m not in MODEL_ORDER]
    cols = [t for t in TASK_ORDER if t in piv.columns]
    lines = ["\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
             "Model & " + " & ".join(TASK_SHORT_NAMES[t] for t in cols) + " \\\\", "\\midrule"]
    for m in rows:
        cells = []
        for t in cols:
            v = piv.loc[m, t]
            s = f"{v:.2f}{marker(qs.loc[m, t])}"
            if v == piv[t].max():
                s = f"\\textcolor{{red}}{{{s}}}"
            elif v == piv[t].min():
                s = f"\\textcolor{{blue}}{{{s}}}"
            cells.append(s)
        lines.append(f"{m} & " + " & ".join(cells) + " \\\\")
    lines += ["\\midrule", "\\textit{Mean} & " + " & ".join(f"{piv[t].mean():.2f}" for t in cols) + " \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results")
    args = ap.parse_args()

    scores = pd.read_csv(os.path.join(args.results, "scores", "scores.csv"))
    scores["q_value"] = float("nan")
    scores["fdr_family"] = ""
    for family, corpora in FAMILIES.items():
        idx = scores["corpus"].isin(corpora)
        if idx.any():
            scores.loc[idx, "q_value"] = benjamini_hochberg(scores.loc[idx, "p_value"].to_numpy())
            scores.loc[idx, "fdr_family"] = family
            print(f"{family}: BH over {int(idx.sum())} tests")

    out_dir = os.path.join(args.results, "tables")
    os.makedirs(out_dir, exist_ok=True)
    scores.to_csv(os.path.join(out_dir, "scores_with_q.csv"), index=False)

    for name, corpus in TABLES:
        sub = scores[scores["corpus"] == corpus]
        if sub.empty:
            continue
        with open(os.path.join(out_dir, f"{name}.tex"), "w") as f:
            f.write(latex_table(sub))
        piv = sub.pivot(index="model", columns="task", values="ntvd").reindex(columns=TASK_ORDER)
        piv.loc["Mean"] = piv.mean()
        piv.round(2).to_csv(os.path.join(out_dir, f"{name}.csv"))
        print(f"\n{name}\n{piv.round(2).to_string()}")

    worst = scores.loc[scores["refusal_ntvd"].idxmax()]
    print(f"\nLargest refusal-rate nTVD: {worst['refusal_ntvd']:.2f} "
          f"({worst['model']}, {worst['corpus']}, {worst['task']})")


if __name__ == "__main__":
    main()
