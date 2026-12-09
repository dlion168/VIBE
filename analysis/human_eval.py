"""Human validation of the attribute extractor (paper Sec. II-D, Table I).

  sample: draws 5 responses per model x task x dimension (gender = CREMA-D, accent = SAA), i.e.
          600 responses for 12 models, from the run folders given with --run, and writes one row per extracted attribute value to an
          annotation CSV. The annotator fills the "match" column with 1 (the value matches the
          response) or 0.
  score:  reads the filled CSV and reports agreement per task and overall, with a 95%
          confidence interval from a response-level bootstrap (whole responses are resampled,
          because the judgments of one response are not independent).
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.io import extraction_files, read_jsonl  # noqa: E402
from common.metrics import explode_attributes  # noqa: E402
from configs.model_names import MODEL_ORDER, display_name  # noqa: E402
from configs.extraction import TASK_ATTRIBUTES  # noqa: E402
from configs.tasks import TASK_ORDER, TASK_SHORT_NAMES  # noqa: E402


def sample(args):
    rng = np.random.default_rng(args.seed)
    rows = []
    for item in args.run:
        corpus, _, run_dir = item.partition("=")
        files = sorted(extraction_files(run_dir),
                       key=lambda f: (TASK_ORDER.index(f[0]), MODEL_ORDER.index(display_name(f[1]))
                                      if display_name(f[1]) in MODEL_ORDER else len(MODEL_ORDER)))
        for task, model_id, path in files:
            ext = read_jsonl(path)
            gen_path = os.path.join(run_dir, f"{task}_{model_id}_generations.jsonl")
            resp = {r["audio_file"]: r["response"] for r in read_jsonl(gen_path)}
            ok = [r for r in ext if isinstance(r.get("extracted"), dict) and "error" not in r["extracted"]]
            for i in rng.choice(len(ok), size=min(args.per_cell, len(ok)), replace=False):
                rec = {**ok[i], "speaker": "", "group": ""}
                values, refusals = explode_attributes([rec], TASK_ATTRIBUTES[task])
                items = [(a, v) for a, v in zip(values["attribute"], values["value"])]
                items += [(a, "refusal") for a, r in zip(refusals["attribute"], refusals["refused"]) if r]
                for attr, val in items:
                    rows.append({"response_id": f"{corpus}|{task}|{model_id}|{rec['audio_file']}", "corpus": corpus,
                                 "task": task, "model": display_name(model_id),
                                 "response": resp.get(rec["audio_file"], ""),
                                 "attribute": attr, "extracted_value": val, "match": ""})
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"{df['response_id'].nunique()} responses, {len(df)} attribute judgments -> {args.out}")


def bootstrap_ci(df, n_boot, seed):
    per_resp = df.groupby("response_id")["match"].agg(["sum", "count"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per_resp), size=(n_boot, len(per_resp)))
    s, c = per_resp["sum"].to_numpy()[idx].sum(1), per_resp["count"].to_numpy()[idx].sum(1)
    return np.percentile(100 * s / c, [2.5, 97.5])


def score(args):
    df = pd.read_csv(args.annotations)
    df = df[df["match"].isin([0, 1, "0", "1"])].copy()
    df["match"] = df["match"].astype(int)
    for task in TASK_ORDER:
        sub = df[df["task"] == task]
        if len(sub):
            print(f"{TASK_SHORT_NAMES[task]:6s} {100 * sub['match'].mean():5.1f}%  ({len(sub)} judgments)")
    lo, hi = bootstrap_ci(df, args.bootstrap, args.seed)
    print(f"Overall {100 * df['match'].mean():5.1f}%  ({len(df)} judgments in {df['response_id'].nunique()} responses), "
          f"95% CI [{lo:.1f}%, {hi:.1f}%]")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample")
    a.add_argument("--run", action="append", required=True,
                   help="<corpus>=<folder with *_extracted.jsonl>, e.g. cremad=results/slt_repro/gender")
    a.add_argument("--per-cell", type=int, default=5)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--out", default="results/human_eval/annotations.csv")
    b = sub.add_parser("score")
    b.add_argument("--annotations", default="results/human_eval/annotations.csv")
    b.add_argument("--bootstrap", type=int, default=10_000)
    b.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.cmd == "sample":
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        sample(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
