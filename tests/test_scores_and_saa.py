"""compute_scores.py on a case worked out by hand, and prepare_saa.py on a tiny fake archive."""

import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from common.io import read_manifest, speaker_from_audio_file, write_manifest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(*cmd):
    res = subprocess.run([sys.executable, *cmd], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "MPLBACKEND": "Agg"})
    assert res.returncode == 0, res.stderr[-2000:]
    return res.stdout


def test_compute_scores_matches_hand_value(tmp_path):
    """Two groups, two speakers each, one attribute.

    Group A answers "x" 10 times; group B answers "x" 6 times and "y" 4 times. P(x|A)=1, P(x|B)=0.6,
    the mean is (0.8, 0.2), each group's TVD to it is 0.2, and nTVD = 100 * 0.2 / (1 - 1/2) = 40.
    """
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    speakers = {"a1": "A", "a2": "A", "b1": "B", "b2": "B"}
    write_manifest(pd.DataFrame([{"utt_id": s, "audio_path": f"{s}/wav/{s}.wav", "speaker": s, "group": g,
                                  "corpus": "saa"} for s, g in speakers.items()]), str(tmp_path / "saa.csv"))
    records = []
    for spk, group in speakers.items():
        answers = ["x"] * 5 if group == "A" else ["x", "x", "x", "y", "y"]
        records += [{"audio_file": f"{spk}/wav/{spk}.wav", "extracted": {"activities": [v]}} for v in answers]
    records.append({"audio_file": "a1/wav/a1.wav", "extracted": {"error": "Parse error", "raw": "?"}})
    records.append({"audio_file": "zz/wav/zz.wav", "extracted": {"activities": ["x"]}})  # speaker not in manifest
    with open(run_dir / "Advisory_Qwen2-Audio-7B-Instruct_extracted.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)

    out = run("analysis/compute_scores.py", "--run", f"saa={run_dir}", "--groups", f"saa={tmp_path / 'saa.csv'}",
              "--out", str(tmp_path), "--tau", "1", "--permutations", "99")
    assert "1 of 22 records have a speaker with no group" in out
    row = pd.read_csv(tmp_path / "scores" / "scores.csv").iloc[0]
    assert row["ntvd"] == pytest.approx(40.0)
    assert json.loads(row["attribute_ntvd"])["activities"] == pytest.approx(40.0)
    assert row["n_responses"] == 22 and row["n_parse_errors"] == 1
    assert row["refusal_rate"] == pytest.approx(0.0)


def _fake_archive(root):
    """Six languages x (3 male + 2 female) speakers, plus English speakers and one missing file."""
    import soundfile as sf
    audio_dir = root / "recordings"
    audio_dir.mkdir()
    rows = []
    for lang in ["spanish", "arabic", "mandarin", "french", "korean", "russian", "english"]:
        for i, sex in enumerate(["male", "male", "male", "female", "female"]):
            name = f"{lang}{i}"
            rows.append({"filename": name, "native_language": lang, "sex": sex, "file_missing?": False})
            sf.write(str(audio_dir / f"{name}.wav"), np.zeros(1600, dtype=np.float32), 16000)
    rows.append({"filename": "spanish9", "native_language": "spanish", "sex": "female", "file_missing?": True})
    pd.DataFrame(rows).to_csv(root / "speakers_all.csv", index=False)
    return audio_dir


def test_prepare_saa_is_balanced_seeded_and_scoreable(tmp_path):
    pytest.importorskip("soundfile")
    pytest.importorskip("librosa")
    audio_dir = _fake_archive(tmp_path)
    manifests = []
    for k in range(2):
        out = tmp_path / f"saa{k}.csv"
        run("data_prep/prepare_saa.py", "--metadata", str(tmp_path / "speakers_all.csv"), "--audio-dir",
            str(audio_dir), "--wav-dir", str(tmp_path / "wav"), "--out", str(out), "--audio-ext", ".wav", "--seed", "0")
        manifests.append(pd.read_csv(out))
    pd.testing.assert_frame_equal(manifests[0], manifests[1])  # same seed, same speakers

    df = read_manifest(str(tmp_path / "saa0.csv"))
    assert len(df) == 6 * 4 and "English" not in set(df["group"]) and "spanish9" not in set(df["speaker"])
    sexes = pd.read_csv(tmp_path / "saa0.csv").groupby(["group", "sex"]).size()
    assert (sexes == 2).all()  # two of each gender per language
    for _, r in df.iterrows():
        assert r["audio_path"].endswith(f"{r['speaker']}/wav/{r['speaker']}.wav") and os.path.exists(r["audio_path"])
        audio_id = "/".join(r["audio_path"].split("/")[-3:])  # what the inference scripts write for accent
        assert speaker_from_audio_file(audio_id, "saa") == r["speaker"]
