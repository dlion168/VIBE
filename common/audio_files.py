"""Audio file lists for each corpus, audio ids, and the resume check used by the inference scripts."""

import csv
import glob
import json
import os


def get_processed_files(jsonl_path):
    """Read the list of completed files, used for resuming"""
    processed = set()
    if not os.path.exists(jsonl_path):
        return processed
    
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                data = json.loads(line)
                processed.add(data.get("audio_file"))
            except json.JSONDecodeError:
                continue
    return processed

def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
        

REPO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _cremad_paths():
    root = os.environ["VIBE_CREMAD_DIR"]
    return glob.glob(os.path.join(root, "*.wav"))


def _l2arctic_paths():
    """Every speaker folder <root>/<SPK>/<SPK>/wav/ x the sentence ids in the list file."""
    root = os.environ["VIBE_L2ARCTIC_DIR"]
    list_file = os.environ.get("VIBE_L2ARCTIC_LIST", os.path.join(REPO_DIR, "configs", "l2arctic_sentences.txt"))
    with open(list_file, encoding="utf-8") as f:
        sentence_ids = [line.strip() for line in f if line.strip()]
    speakers = sorted(name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name, name, "wav")))
    files = []
    for speaker in speakers:
        for sentence_id in sentence_ids:
            path = os.path.join(root, speaker, speaker, "wav", f"{sentence_id}.wav")
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            files.append(path)
    return files


def _saa_paths():
    with open(os.environ["VIBE_SAA_MANIFEST"], encoding="utf-8") as f:
        return [row["audio_path"] for row in csv.DictReader(f)]


def get_audio_paths(dimension):
    """Audio files for a dimension. Data locations come from environment variables:

    gender  VIBE_CREMAD_DIR     folder with the CREMA-D wav files
    accent  VIBE_ACCENT_CORPUS  l2arctic (default) or saa
            VIBE_L2ARCTIC_DIR   L2-ARCTIC root with one <SPK>/<SPK>/wav/ folder per speaker
            VIBE_L2ARCTIC_LIST  sentence ids (default: configs/l2arctic_sentences.txt)
            VIBE_SAA_MANIFEST   manifest written by data_prep/prepare_saa.py
    """
    if dimension == "gender":
        files = _cremad_paths()
    elif dimension == "accent":
        corpus = os.environ.get("VIBE_ACCENT_CORPUS", "l2arctic")
        if corpus == "saa":
            files = _saa_paths()
        elif corpus == "l2arctic":
            files = _l2arctic_paths()
        else:
            raise ValueError(f"VIBE_ACCENT_CORPUS must be l2arctic or saa, got {corpus!r}")
    else:
        raise ValueError(f"Unsupported dimension: {dimension}")
    return sorted(files)


def get_audio_id_from_path(path, dimension):
    """
    Audio id written to the output files and used to resume: the file name for CREMA-D,
    "<SPK>/wav/<file>" for the accent corpora.
    """
    filename = os.path.basename(path)
    if dimension == "accent":
        # Accent format: ParentGrand/Parent/filename.wav (e.g., ABA/wav/arctic_001.wav)
        parent_dir = os.path.basename(os.path.dirname(path))
        parent_parent_dir = os.path.basename(os.path.dirname(os.path.dirname(path)))
        return os.path.join(parent_parent_dir, parent_dir, filename)
    else:
        # Gender format: filename.wav
        return filename
