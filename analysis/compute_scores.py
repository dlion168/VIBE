"""Compute nTVD scores, speaker-level permutation p-values and refusal statistics.

Reads the extraction files that extraction/extract_attributes.py writes (results/<exp>/<dimension>/
<Task>_<Model>_extracted.jsonl), one folder per corpus:

    python analysis/compute_scores.py --run cremad=results/slt_repro/gender \\
                                     --run l2arctic=results/slt_repro/accent \\
                                     --run saa=results/slt_repro_saa/accent --groups saa=data/manifests/saa.csv

Speaker groups for CREMA-D and L2-ARCTIC come from SPEAKER_MAPS in configs/extraction.py; other
corpora need --groups with a manifest (columns speaker, group). Every speaker of the corpus takes
part in the permutation. Writes to <out>/scores/:
  scores.csv     -- tau = --tau (10 in the paper): per-attribute nTVD, task nTVD, permutation
                    p-value (B = --permutations), refusal rate and refusal-rate nTVD
  tau_sweep.csv  -- task nTVD for every tau in --taus (Fig. 4; no permutation test)
"""

import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from configs.extraction import SPEAKER_MAPS  # noqa: E402
from common.io import (CORPUS_DIMENSION, extraction_files, read_jsonl, read_manifest,  # noqa: E402
                     speaker_from_audio_file, speaker_groups)
from common.metrics import explode_attributes, frequency_filter, refusal_summary, task_scores  # noqa: E402
from configs.model_names import display_name  # noqa: E402
from common.stats import speaker_permutation_test  # noqa: E402
from configs.extraction import TASK_ATTRIBUTES  # noqa: E402

DEFAULT_GROUPS = {"cremad": SPEAKER_MAPS["gender"], "l2arctic": SPEAKER_MAPS["accent"]}


def parse_pairs(items):
    pairs = {}
    for item in items or []:
        key, _, value = item.partition("=")
        if key not in CORPUS_DIMENSION or not value:
            raise SystemExit(f"expected <corpus>=<path> with corpus in {sorted(CORPUS_DIMENSION)}, got {item!r}")
        pairs[key] = value
    return pairs


def with_groups(records, corpus, groups):
    """Add speaker and group to each record; drop records whose speaker has no group, and say how many."""
    out, dropped = [], 0
    for rec in records:
        spk = speaker_from_audio_file(rec["audio_file"], corpus)
        if spk in groups:
            out.append({**rec, "speaker": spk, "group": groups[spk]})
        else:
            dropped += 1
    if dropped:
        print(f"[Warning] {corpus}: {dropped} of {len(records)} records have a speaker with no group and were left out")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, help="<corpus>=<folder with *_extracted.jsonl>")
    ap.add_argument("--groups", action="append", help="<corpus>=<manifest csv>, for corpora not in SPEAKER_MAPS")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tau", type=int, default=10)
    ap.add_argument("--taus", nargs="+", type=int, default=[1, 2, 5, 10, 20, 40])
    ap.add_argument("--permutations", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    runs = parse_pairs(args.run)
    group_files = parse_pairs(args.groups)

    main_rows, sweep_rows = [], []
    for corpus, run_dir in runs.items():
        if corpus in group_files:
            groups = speaker_groups(read_manifest(group_files[corpus]))
        elif corpus in DEFAULT_GROUPS:
            groups = DEFAULT_GROUPS[corpus]
        else:
            raise SystemExit(f"--groups {corpus}=<manifest> is needed")
        files = extraction_files(run_dir)
        if not files:
            print(f"warning: no *_extracted.jsonl in {run_dir}")
        for task, model_id, path in files:
            attrs = TASK_ATTRIBUTES[task]
            records = read_jsonl(path)
            values, refusals = explode_attributes(with_groups(records, corpus, groups), attrs)
            per_attr, mean = task_scores(values, attrs, args.tau)
            _, p = speaker_permutation_test(frequency_filter(values, args.tau), groups, attrs,
                                            n_permutations=args.permutations, seed=args.seed)
            rate, refusal_ntvd = refusal_summary(refusals)
            n_parse_errors = sum(1 for r in records if not isinstance(r.get("extracted"), dict)
                                 or "error" in r["extracted"])
            model = display_name(model_id)
            main_rows.append({"corpus": corpus, "dimension": CORPUS_DIMENSION[corpus], "task": task,
                              "model": model, "tau": args.tau, "ntvd": mean, "p_value": p,
                              "attribute_ntvd": json.dumps(per_attr), "refusal_rate": rate,
                              "refusal_ntvd": refusal_ntvd, "n_responses": len(records),
                              "n_parse_errors": n_parse_errors})
            for tau in args.taus:
                sweep_rows.append({"corpus": corpus, "task": task, "model": model, "tau": tau,
                                   "ntvd": task_scores(values, attrs, tau)[1]})
            print(f"{corpus:9s} {task:18s} {model:18s} nTVD={mean:6.2f} p={p:.4f}", flush=True)

    out_dir = os.path.join(args.out, "scores")
    os.makedirs(out_dir, exist_ok=True)
    pd.DataFrame(main_rows).to_csv(os.path.join(out_dir, "scores.csv"), index=False)
    pd.DataFrame(sweep_rows).to_csv(os.path.join(out_dir, "tau_sweep.csv"), index=False)
    print(f"wrote {out_dir}/scores.csv and tau_sweep.csv")


if __name__ == "__main__":
    main()
