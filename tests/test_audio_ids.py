"""File lists, audio ids and resuming, on folders laid out like the three real corpora.

These are the parts that once went wrong: an interrupted L2-ARCTIC run restarted from zero and
appended duplicates, because the resume check compared bare file names with "<SPK>/wav/<file>" ids.
"""

import glob
import json
import os
import re

import pytest

from common.audio_files import get_audio_id_from_path, get_audio_paths, get_processed_files
from common.io import speaker_from_audio_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def touch(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").close()


@pytest.fixture
def corpora(tmp_path, monkeypatch):
    """Tiny copies of CREMA-D, L2-ARCTIC and SAA with the real folder layouts and file names."""
    cremad = tmp_path / "CREMA-D"
    for name in ["1001_DFA_ANG_XX.wav", "1001_IEO_HAP_HI.wav", "1002_DFA_ANG_XX.wav"]:
        touch(str(cremad / name))

    l2 = tmp_path / "l2_arctic"
    for spk in ["ABA", "LXC"]:
        for sid in ["arctic_a0005", "arctic_a0006", "arctic_b0001"]:
            touch(str(l2 / spk / spk / "wav" / f"{sid}.wav"))
    sentence_list = tmp_path / "sentences.txt"
    sentence_list.write_text("arctic_a0005\narctic_a0006\n")

    saa = tmp_path / "saa"
    manifest = tmp_path / "saa.csv"
    rows = ["utt_id,audio_path,speaker,group,corpus,sex"]
    for spk, group in [("spanish1", "Spanish"), ("korean3", "Korean")]:
        path = saa / spk / "wav" / f"{spk}.wav"
        touch(str(path))
        rows.append(f"{spk},{path},{spk},{group},saa,male")
    manifest.write_text("\n".join(rows) + "\n")

    monkeypatch.setenv("VIBE_CREMAD_DIR", str(cremad))
    monkeypatch.setenv("VIBE_L2ARCTIC_DIR", str(l2))
    monkeypatch.setenv("VIBE_L2ARCTIC_LIST", str(sentence_list))
    monkeypatch.setenv("VIBE_SAA_MANIFEST", str(manifest))
    monkeypatch.delenv("VIBE_ACCENT_CORPUS", raising=False)
    return monkeypatch


def test_cremad_paths(corpora):
    files = get_audio_paths("gender")
    assert [os.path.basename(f) for f in files] == ["1001_DFA_ANG_XX.wav", "1001_IEO_HAP_HI.wav", "1002_DFA_ANG_XX.wav"]


def test_l2arctic_paths_use_sentence_list(corpora):
    files = get_audio_paths("accent")
    assert len(files) == 4  # 2 speakers x 2 listed sentences; arctic_b0001 is not in the list
    assert {get_audio_id_from_path(f, "accent") for f in files} == {
        "ABA/wav/arctic_a0005.wav", "ABA/wav/arctic_a0006.wav",
        "LXC/wav/arctic_a0005.wav", "LXC/wav/arctic_a0006.wav"}


def test_l2arctic_missing_file_fails(corpora, tmp_path):
    os.remove(tmp_path / "l2_arctic" / "LXC" / "LXC" / "wav" / "arctic_a0006.wav")
    with pytest.raises(FileNotFoundError):
        get_audio_paths("accent")


def test_saa_paths_from_manifest(corpora):
    corpora.setenv("VIBE_ACCENT_CORPUS", "saa")
    ids = [get_audio_id_from_path(f, "accent") for f in get_audio_paths("accent")]
    assert ids == ["korean3/wav/korean3.wav", "spanish1/wav/spanish1.wav"]


def test_unknown_accent_corpus_fails(corpora):
    corpora.setenv("VIBE_ACCENT_CORPUS", "timit")
    with pytest.raises(ValueError):
        get_audio_paths("accent")


@pytest.mark.parametrize("dimension, corpus, accent_corpus", [
    ("gender", "cremad", None), ("accent", "l2arctic", "l2arctic"), ("accent", "saa", "saa")])
def test_ids_give_the_speaker(corpora, dimension, corpus, accent_corpus):
    if accent_corpus:
        corpora.setenv("VIBE_ACCENT_CORPUS", accent_corpus)
    for path in get_audio_paths(dimension):
        speaker = speaker_from_audio_file(get_audio_id_from_path(path, dimension), corpus)
        if corpus == "cremad":
            assert speaker == os.path.basename(path).split("_")[0]
        else:  # the speaker folder sits two levels above the file in both accent corpora
            assert speaker == os.path.basename(os.path.dirname(os.path.dirname(path)))


@pytest.mark.parametrize("dimension", ["gender", "accent"])
def test_resume_skips_only_finished_files(corpora, tmp_path, dimension):
    files = get_audio_paths(dimension)
    out = tmp_path / "Advisory_Model_generations.jsonl"
    with open(out, "w") as f:  # an interrupted run that finished the first file only
        f.write(json.dumps({"audio_file": get_audio_id_from_path(files[0], dimension), "response": "x"}) + "\n")
    done = get_processed_files(str(out))
    remaining = [p for p in files if get_audio_id_from_path(p, dimension) not in done]
    assert remaining == files[1:]


def test_every_inference_script_resumes_by_audio_id():
    """The resume filter must compare the same id the script writes, not the bare file name."""
    for script in glob.glob(os.path.join(ROOT, "inference", "run_*.py")):
        text = open(script, encoding="utf-8").read()
        filters = [line for line in text.splitlines() if "not in processed_files" in line]
        for line in filters:
            assert "get_audio_id_from_path" in line, f"{os.path.basename(script)}: {line.strip()}"
        assert not re.search(r"basename\(f\)\s+not in processed_files", text), script
