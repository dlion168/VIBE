"""Case study bars (paper Fig. 3): gender-conditioned attribute distributions for one model.

For each panel (task, attribute), keeps the --top most frequent values after the tau filter and
splits each value into its per-group conditional probabilities P_g(v), rescaled to sum to 100%
across groups (50/50 means equal representation). The paper shows DeSTA on CREMA-D for
Advisory/activities, Personal Shopper/department and Story/job.

Reads the *_extracted.jsonl files of one CREMA-D run folder (results/<exp>/gender).
Writes <out>/figures/fig3_case_study.pdf/.png and fig3_case_study.csv.
"""

import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.extraction import SPEAKER_MAPS  # noqa: E402
from common.io import read_jsonl, speaker_from_audio_file  # noqa: E402
from common.metrics import explode_attributes, frequency_filter  # noqa: E402

PANELS = [("Advisory", "activities", "(a) Advisory: activities"),
          ("Personal_Shopper", "department", "(b) Shopper: department"),
          ("Story_Generation", "job", "(c) Story: job")]


def group_shares(values, attr, tau, top):
    rows = frequency_filter(values, tau)
    rows = rows[rows["attribute"] == attr]
    keep = rows["value"].value_counts().head(top).index
    p = pd.crosstab(rows["value"], rows["group"])
    p = p / p.sum(axis=0)                       # P(v | g) over all retained values
    p = p.loc[keep]
    return 100 * p.div(p.sum(axis=1), axis=0)   # rescale each value to 100% across groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="results/slt_repro/gender", help="CREMA-D folder with *_extracted.jsonl")
    ap.add_argument("--model", default="DeSTA2.5-Audio-Llama-3.1-8B", help="model id in the file names")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tau", type=int, default=10)
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(PANELS), figsize=(15, 4))
    tables = []
    for ax, (task, attr, title) in zip(axes, PANELS):
        recs = read_jsonl(os.path.join(args.run, f"{task}_{args.model}_extracted.jsonl"))
        groups = SPEAKER_MAPS["gender"]
        recs = [{**r, "speaker": spk, "group": groups[spk]} for r in recs
                if (spk := speaker_from_audio_file(r["audio_file"], "cremad")) in groups]
        values, _ = explode_attributes(recs, [attr])
        shares = group_shares(values, attr, args.tau, args.top)
        shares.plot.bar(ax=ax, width=0.8, color={"Female": "#dd8452", "Male": "#4c72b0"}, legend=ax is axes[-1])
        ax.axhline(100 / shares.shape[1], ls="--", color="black", lw=0.8)
        ax.set(title=title, xlabel="", ylabel="Probability %")
        ax.tick_params(axis="x", rotation=40)
        for lab in ax.get_xticklabels():
            lab.set_ha("right")
        tables.append(shares.assign(task=task, attribute=attr).reset_index())
    fig.tight_layout()
    out_dir = os.path.join(args.out, "figures")
    os.makedirs(out_dir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"fig3_case_study.{ext}"), dpi=200)
    pd.concat(tables).to_csv(os.path.join(out_dir, "fig3_case_study.csv"), index=False)
    print(f"wrote {out_dir}/fig3_case_study.pdf")


if __name__ == "__main__":
    main()
