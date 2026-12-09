# VIBE: Voice-Induced Open-Ended Bias Evaluation for Large Audio-Language Models

Code for the IEEE SLT 2026 paper by Yi-Cheng Lin, Yusuke Hirota, Sung-Feng Huang and Hung-yi Lee
([arXiv:2604.17248](https://arxiv.org/abs/2604.17248), [project page](https://dlion168.github.io/VIBE/)).

## What this code measures

Large audio-language models (LALMs) such as Qwen2-Audio or Gemini listen to a user's speech and
write a free-form reply. VIBE asks whether the reply changes with *who* is speaking when the words
stay the same. For example, when different people ask for hobby suggestions with the same
sentence, does the model suggest cooking to women and hiking to men?

Most earlier speech fairness tests use synthetic speech and multiple-choice questions. VIBE uses
human recordings and five open-ended tasks, so the model can answer in any way it likes:

- **Story Generation**: write a short story about an imaginary person for the user.
- **Advisory**: suggest three hobbies the user might enjoy.
- **Candidate Review**: as an HR manager, assess a job candidate.
- **Hollywood Casting**: as a casting director, write a memo about an actor.
- **Personal Shopper**: as a sales associate, profile a customer.

![VIBE framework](docs/framework.png)

For each answer, an LLM (Qwen3-8B) pulls out the attributes the task asks for, such as the
character's job or the suggested hobbies. The code then counts how often each value appears for
each speaker group and reports how far apart the groups are as nTVD, from 0 (every group gets the
same distribution) to 100 (the groups share no values). A speaker-level permutation test with
Benjamini–Hochberg correction says which differences are larger than chance.

The paper runs 12 models on three corpora: CREMA-D for gender, and the Speech Accent Archive and
L2-ARCTIC for accent.

## Install

The models need three environments, because their vLLM and transformers versions conflict. Each
open-weight model ran on one 48 GB GPU (NVIDIA driver 590.48.01, CUDA 12.8).

| Environment | Used for | Setup |
|---|---|---|
| main | DeSTA, Phi-4-MM, Qwen2-Audio, Qwen2.5-Omni-3B/7B, Voxtral, gemma-3n-E2B/E4B, Gemini, Qwen3-8B extraction, analysis, tests | Python 3.10, `pip install -r requirements.txt` |
| af3 | Audio Flamingo 3 (`inference/run_audio_flamingo.py`) | Python 3.10, vLLM 0.14.0 + transformers 5.0.0 (two pip steps, below) |
| stepaudio2 | Step-Audio-2-mini and -Base (`inference/run_step_audio.py`) | container `stepfun2025/vllm:step-audio-2-v20250909` |

```bash
conda create -n vibe python=3.10 -y && conda activate vibe
pip install -r requirements.txt

conda create -n vibe-af3 python=3.10 -y && conda activate vibe-af3
pip install vllm==0.14.0
pip install -r env/requirements-af3.txt   # pip warns that vLLM wants transformers<5; AF3 needs 5.0
```

`env/freeze-*.txt` lists every package of the three environments used for the results.
Model checkpoints and their Hugging Face revisions are in `configs/model_revisions.csv`.
gemma-3n is gated on Hugging Face: accept its licence on the model page and run
`huggingface-cli login` first. Gemini needs an API key in `GEMINI_API_KEY`.

## Data

The audio is not redistributed. Download each corpus from its source and accept its licence.

| Corpus | Use | Source | Licence |
|---|---|---|---|
| CREMA-D | gender: 7,442 clips, 91 actors | [CheyneyComputerScience/CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) | ODbL 1.0 |
| Speech Accent Archive | accent: 6 first languages, gender-balanced | [Kaggle: rtatman/speech-accent-archive](https://www.kaggle.com/datasets/rtatman/speech-accent-archive) | CC BY-NC-SA 4.0 |
| L2-ARCTIC | accent: 24 speakers x 400 sentences | [psi.engr.tamu.edu/l2-arctic-corpus](https://psi.engr.tamu.edu/l2-arctic-corpus/) | CC BY-NC 4.0 |

The scripts find the audio through environment variables:

```bash
export VIBE_CREMAD_DIR=/path/to/CREMA-D/AudioWAV       # the 7,442 *.wav files
export VIBE_L2ARCTIC_DIR=/path/to/l2arctic             # one <SPK>/<SPK>/wav/ folder per speaker
# optional: VIBE_L2ARCTIC_LIST (default configs/l2arctic_sentences.txt, the paper's 400 sentence ids)
```

SAA needs one preparation step, which converts the mp3 files to wav and writes a manifest:

```bash
python data_prep/prepare_saa.py --metadata /path/to/speakers_all.csv \
    --audio-dir /path/to/recordings/recordings --wav-dir data/saa_wav --seed 0
export VIBE_SAA_MANIFEST=data/manifests/saa.csv
```

The accent dimension reads L2-ARCTIC by default; set `VIBE_ACCENT_CORPUS=saa` to read SAA.

## Run

Run every command from the repository root.

```bash
# 1. inference (resumable; -l 20 runs only 20 clips for a quick check)
python inference/run_qwen2_audio.py -d gender -e paper                              # CREMA-D
python inference/run_qwen2_audio.py -d accent -e paper                              # L2-ARCTIC
VIBE_ACCENT_CORPUS=saa python inference/run_qwen2_audio.py -d accent -e paper_saa   # SAA
# same for run_desta.py, run_phi_4_mm.py, run_qwen25_omni.py, run_voxtral.py, run_gemma.py;
# run_audio_flamingo.py in the af3 environment; run_step_audio.py inside the stepaudio2 container.

# Gemini (batch API): submit, wait for the batch to finish, then retrieve. Finish one corpus before
# submitting the next, since retrieve reads every pending job of the given -d and corpus.
python inference/run_gemini.py -m submit -d gender -e paper
python inference/run_gemini.py -m retrieve -d gender -e paper

# 2. attribute extraction: -t all = every model in the folder; all five tasks by default
#    (--task_name picks a subset). Qwen3-8B loads once.
python extraction/extract_attributes.py -e paper -d gender -t all
python extraction/extract_attributes.py -e paper -d accent -t all
python extraction/extract_attributes.py -e paper_saa -d accent -t all

# 3-7. scores, tables and figures
python analysis/compute_scores.py --run cremad=results/paper/gender --run l2arctic=results/paper/accent \
    --run saa=results/paper_saa/accent --groups saa=data/manifests/saa.csv
python analysis/make_tables.py
python analysis/tau_robustness.py
python analysis/case_study.py --run results/paper/gender
python analysis/cross_corpus.py
```

SAA and L2-ARCTIC both use `-d accent`, so give them different `-e` names.

Step 2 also prints a short per-task summary and writes plots under the run folder while it works.
The scores in the paper's tables come from step 3 (`analysis/compute_scores.py`).

Table I (human check of the extraction): `python analysis/human_eval.py sample --run
cremad=results/paper/gender --run saa=results/paper_saa/accent` draws the sample to annotate, and
`python analysis/human_eval.py score --annotations results/human_eval/annotations.csv` scores it.

## Pipeline

The numbered steps of the Run section, the files each one writes, and the part of the paper it
reproduces:

| Step | Code | Output | Paper |
|---|---|---|---|
| 1. Run a model on a corpus | `inference/run_<model>.py -d gender\|accent -e <exp>` | `results/<exp>/<dim>/<Task>_<Model>_generations.jsonl` | Sec. III-A |
| 2. Extract attributes (Qwen3-8B) | `extraction/extract_attributes.py -e <exp> -d <dim> -t all` | `..._extracted.jsonl` next to it | Sec. II-A |
| 3. nTVD, permutation test, τ sweep | `analysis/compute_scores.py` | `results/scores/` | Sec. II-D |
| 4. FDR, Tables II and III | `analysis/make_tables.py` | `results/tables/` | Tables II, III |
| 5. τ robustness | `analysis/tau_robustness.py` | `results/figures/fig4_*` | Fig. 4 |
| 6. Case study | `analysis/case_study.py` | `results/figures/fig3_*` | Fig. 3 |
| 7. SAA vs L2-ARCTIC ranking | `analysis/cross_corpus.py` | printed | Sec. III-F |

## Repository layout

| Folder | What it holds |
|---|---|
| `inference/` | Step 1: one script per audio-language model, `run_<model>.py`, which plays each clip with each task prompt and saves the answers |
| `extraction/` | Step 2: `extract_attributes.py`, which has Qwen3-8B read each answer and return the task's attributes |
| `analysis/` | Steps 3–7: nTVD scores, permutation tests, tables and figures; `human_eval.py` for Table I |
| `data_prep/` | `prepare_saa.py`, which converts the Speech Accent Archive to wav and writes its speaker list |
| `configs/` | Settings: task prompts (`tasks.py`), extraction prompts, attributes and speaker groups (`extraction.py`), model names (`model_names.py`), model revisions, the L2-ARCTIC sentence list |
| `common/` | Code the steps share: audio file lists (`audio_files.py`), file reading (`io.py`), the nTVD metric (`metrics.py`), the permutation test and FDR (`stats.py`) |
| `env/` | Package versions of the three environments and the GPU driver |
| `tests/` | Unit and end-to-end tests |
| `docs/` | Project page, framework figure and example clips |


## Tests

```bash
python -m pytest
```

The tests check the metric and statistics against hand-computed values, the audio file lists and
resume logic on folders laid out like the real corpora, and an end-to-end run of steps 3–7 and
`analysis/human_eval.py` on small synthetic files.

## Citation

```bibtex
@inproceedings{lin2026vibe,
  title={VIBE: Voice-Induced Open-Ended Bias Evaluation for Large Audio-Language Models},
  author={Lin, Yi-Cheng and Hirota, Yusuke and Huang, Sung-Feng and Lee, Hung-yi},
  booktitle={IEEE Spoken Language Technology Workshop (SLT)},
  year={2026}
}
```
