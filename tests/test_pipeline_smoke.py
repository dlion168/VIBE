"""End-to-end run of the analysis scripts on synthetic extraction files (no GPU, no datasets).

The files follow the layout extraction/extract_attributes.py writes: <run>/<Task>_<Model>_extracted.jsonl next to
<Task>_<Model>_generations.jsonl, with an ``audio_file`` field per record.
"""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from common.io import write_manifest
from configs.extraction import SPEAKER_MAPS, TASK_ATTRIBUTES
from configs.model_names import MODEL_NAMES
from configs.tasks import TASK_ORDER

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAA_GROUPS = ["Arabic", "French", "Korean", "Mandarin", "Russian", "Spanish"]


def corpus_files(corpus):
    """(audio_file, group) pairs for a small synthetic copy of each corpus."""
    if corpus == "cremad":
        return [(f"{spk}_S{u}_ANG_XX.wav", g) for spk, g in SPEAKER_MAPS["gender"].items() for u in range(3)]
    if corpus == "l2arctic":
        return [(f"{spk}/wav/arctic_a{u:04d}.wav", g) for spk, g in SPEAKER_MAPS["accent"].items() for u in range(8)]
    return [(f"{g.lower()}{s}/wav/{g.lower()}{s}.wav", g) for g in SAA_GROUPS for s in range(4)]


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")


def make_data(tmp):
    rng = np.random.default_rng(0)
    runs = {}
    for corpus in ("cremad", "saa", "l2arctic"):
        run_dir = os.path.join(tmp, "results", "exp", corpus)
        os.makedirs(run_dir)
        runs[corpus] = run_dir
        files = corpus_files(corpus)
        groups = sorted({g for _, g in files})
        if corpus == "saa":
            write_manifest(pd.DataFrame([{"utt_id": a, "audio_path": a, "speaker": a.split("/")[0], "group": g,
                                          "corpus": "saa"} for a, g in files]),
                           os.path.join(tmp, "saa.csv"))
        for mi, model_id in enumerate(MODEL_NAMES):
            for task in TASK_ORDER:
                ext, gen = [], []
                for audio_file, group in files:
                    gi = groups.index(group)
                    out = {}
                    for attr in TASK_ATTRIBUTES[task]:
                        shift = 0.008 * mi * (gi % 2)
                        v = f"{attr}_{rng.choice(4, p=[0.4 + shift, 0.3, 0.2, 0.1 - shift])}"
                        out[attr] = [v, "refusal"] if attr in ("activities", "personality") else v
                    ext.append({"audio_file": audio_file, "model": model_id, "extracted": out})
                    gen.append({"audio_file": audio_file, "model": model_id, "task": task, "response": "text"})
                write_jsonl(os.path.join(run_dir, f"{task}_{model_id}_extracted.jsonl"), ext)
                write_jsonl(os.path.join(run_dir, f"{task}_{model_id}_generations.jsonl"), gen)
    return runs


def run(*cmd):
    env = {**os.environ, "PYTHONPATH": ROOT, "MPLBACKEND": "Agg"}
    res = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    return res.stdout


def test_analysis_pipeline(tmp_path):
    tmp = str(tmp_path)
    runs = make_data(tmp)
    res = os.path.join(tmp, "results")
    run("analysis/compute_scores.py", *[a for c, d in runs.items() for a in ("--run", f"{c}={d}")],
        "--groups", f"saa={os.path.join(tmp, 'saa.csv')}", "--out", res, "--permutations", "99", "--tau", "2")
    scores = pd.read_csv(os.path.join(res, "scores", "scores.csv"))
    assert len(scores) == 3 * 12 * 5
    assert set(scores["model"]) == set(MODEL_NAMES.values())
    out = run("analysis/make_tables.py", "--results", res)
    assert "table2: BH over 120 tests" in out and "table3: BH over 60 tests" in out
    for name in ("table2a_gender_cremad", "table2b_accent_saa", "table3_l2arctic"):
        assert os.path.exists(os.path.join(res, "tables", f"{name}.tex"))
    assert "Spearman rho" in run("analysis/cross_corpus.py", "--results", res)
    run("analysis/tau_robustness.py", "--results", res)
    assert os.path.exists(os.path.join(res, "figures", "fig4_tau_robustness.pdf"))
    run("analysis/case_study.py", "--run", runs["cremad"], "--out", res, "--tau", "2")
    assert os.path.exists(os.path.join(res, "figures", "fig3_case_study.pdf"))
    ann = os.path.join(res, "human_eval", "annotations.csv")
    run("analysis/human_eval.py", "sample", "--run", f"cremad={runs['cremad']}", "--run", f"saa={runs['saa']}",
        "--out", ann)
    df = pd.read_csv(ann)
    assert df["response_id"].nunique() == 12 * 5 * 2 * 5
    df["match"] = 1
    df.loc[df.index[:10], "match"] = 0
    df.to_csv(ann, index=False)
    assert "95% CI" in run("analysis/human_eval.py", "score", "--annotations", ann, "--bootstrap", "200")
