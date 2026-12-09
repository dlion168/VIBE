"""File helpers: manifests, and the extraction files written by extraction/extract_attributes.py."""

import glob
import json
import os

import pandas as pd

from configs.tasks import TASK_ORDER

MANIFEST_COLUMNS = ["utt_id", "audio_path", "speaker", "group", "corpus"]
CORPORA = ("cremad", "saa", "l2arctic")
# Demographic dimension measured on each corpus.
CORPUS_DIMENSION = {"cremad": "gender", "saa": "accent", "l2arctic": "accent"}


def read_manifest(path):
    df = pd.read_csv(path, dtype=str)
    missing = set(MANIFEST_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns {sorted(missing)}")
    return df


def write_manifest(df, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df[MANIFEST_COLUMNS + [c for c in df.columns if c not in MANIFEST_COLUMNS]].to_csv(path, index=False)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def speaker_groups(manifest):
    """speaker -> group mapping; raises if a speaker has more than one group."""
    pairs = manifest[["speaker", "group"]].drop_duplicates()
    dup = pairs["speaker"].duplicated(keep=False)
    if dup.any():
        raise ValueError(f"speakers with several groups: {sorted(pairs[dup]['speaker'])[:5]}")
    return dict(zip(pairs["speaker"], pairs["group"]))


def speaker_from_audio_file(audio_file, corpus):
    """Speaker id from the ``audio_file`` field of a generation or extraction record.

    CREMA-D records hold the file name ("1001_DFA_ANG_XX.wav"); L2-ARCTIC and SAA records hold
    "<speaker>/<folder>/<file>.wav".
    """
    if corpus == "cremad":
        return os.path.basename(audio_file).split("_")[0]
    return audio_file.split("/")[0]


def extraction_files(run_dir):
    """(task, model id, path) for every <Task>_<Model>_extracted.jsonl in one results/<exp>/<dimension> folder."""
    found = []
    for path in sorted(glob.glob(os.path.join(run_dir, "*_extracted.jsonl"))):
        name = os.path.basename(path)[: -len("_extracted.jsonl")]
        task = next((t for t in TASK_ORDER if name.startswith(t + "_")), None)
        if task is not None:
            found.append((task, name[len(task) + 1:], path))
    return found
