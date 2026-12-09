"""Build the Speech Accent Archive manifest (accent dimension, main accent corpus).

The paper uses the 2 February 2025 version of the archive, the six most common non-English
native languages (Spanish, Arabic, Mandarin, French, Korean, Russian) and a gender-balanced
subset of 406 speakers, one recording (the shared elicitation paragraph) per speaker.

Input: a metadata CSV with one row per speaker and a folder of recordings. Column names default
to the Kaggle "speech-accent-archive" schema (speakers_all.csv) and can be changed with flags.
Recordings are converted to mono WAV at their original sampling rate so every model backend
(including the Gemini file API) reads the same files.

Balancing rule: within each language, keep min(#male, #female) speakers of each gender, chosen
uniformly at random with --seed from the speakers of the larger gender.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.io import write_manifest  # noqa: E402

LANGUAGES = ["spanish", "arabic", "mandarin", "french", "korean", "russian"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True, help="speaker metadata CSV")
    ap.add_argument("--audio-dir", required=True, help="folder with the recordings")
    ap.add_argument("--wav-dir", required=True, help="where to write the converted WAV files")
    ap.add_argument("--out", default="data/manifests/saa.csv")
    ap.add_argument("--audio-ext", default=".mp3")
    ap.add_argument("--col-file", default="filename")
    ap.add_argument("--col-language", default="native_language")
    ap.add_argument("--col-sex", default="sex")
    ap.add_argument("--col-missing", default="file_missing?", help="boolean column; ignored if absent")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    meta = pd.read_csv(args.metadata)
    meta["lang"] = meta[args.col_language].astype(str).str.strip().str.lower()
    meta["sex_"] = meta[args.col_sex].astype(str).str.strip().str.lower()
    meta["file"] = meta[args.col_file].astype(str).str.strip()
    if args.col_missing in meta.columns:
        meta = meta[~meta[args.col_missing].astype(str).str.lower().isin(["true", "1"])]
    meta = meta[meta["sex_"].isin(["male", "female"])]
    meta = meta[meta["file"].map(lambda f: os.path.exists(os.path.join(args.audio_dir, f + args.audio_ext)))]
    meta = meta.drop_duplicates("file")

    top = meta[meta["lang"] != "english"]["lang"].value_counts().head(6)
    print("Six most common non-English native languages in this metadata:")
    print(top.to_string())
    if set(top.index) != set(LANGUAGES):
        print(f"WARNING: the paper uses {LANGUAGES}; this metadata gives a different top six.")

    rng = np.random.default_rng(args.seed)
    keep = []
    for lang in LANGUAGES:
        sub = meta[meta["lang"] == lang].sort_values("file")
        males, females = sub[sub["sex_"] == "male"], sub[sub["sex_"] == "female"]
        n = min(len(males), len(females))
        for part in (males, females):
            idx = np.sort(rng.choice(len(part), size=n, replace=False))
            keep.append(part.iloc[idx])
        print(f"  {lang:9s} male={len(males):3d} female={len(females):3d} -> keep {n} + {n}")
    sel = pd.concat(keep)

    import librosa
    import soundfile as sf

    os.makedirs(args.wav_dir, exist_ok=True)
    rows = []
    for _, r in sel.iterrows():
        src = os.path.join(args.audio_dir, r["file"] + args.audio_ext)
        # <speaker>/wav/<speaker>.wav: the eval scripts store the last three path parts as
        # audio_file, and the scorer reads the speaker from the first of them.
        dst = os.path.abspath(os.path.join(args.wav_dir, r["file"], "wav", r["file"] + ".wav"))
        if not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            y, sr = librosa.load(src, sr=None, mono=True)
            sf.write(dst, y, sr)
        rows.append({"utt_id": r["file"], "audio_path": dst, "speaker": r["file"],
                     "group": r["lang"].capitalize(), "corpus": "saa", "sex": r["sex_"]})
    df = pd.DataFrame(rows)
    write_manifest(df, args.out)
    print(f"{len(df)} speakers -> {args.out}")
    if len(df) != 406:
        print("WARNING: the paper's subset has 406 speakers; check the archive version and filters.")


if __name__ == "__main__":
    main()
