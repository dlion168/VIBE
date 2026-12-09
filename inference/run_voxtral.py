"""Voxtral-Mini-3B inference, written for the SLT version in the style of run_qwen2_audio.py.

Same data loading, length sorting, batch size, zero-padding within a batch, greedy decoding,
resume logic and output format as the other inference scripts. Voxtral has no system prompt, so
the user turn holds the audio followed by the task instruction.
"""

import os
import sys
# Must be set before importing vllm to avoid CUDA initialization failures
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

import json
import librosa
import numpy as np
import argparse
import gc
import torch
import datetime
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import destroy_model_parallel
from mistral_common.audio import Audio
from mistral_common.protocol.instruct.chunk import AudioChunk, RawAudio, TextChunk
from mistral_common.protocol.instruct.messages import UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from huggingface_hub import hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repository root
from configs.tasks import TASKS  # noqa: E402
from common.audio_files import get_processed_files, ensure_dir, get_audio_paths, get_audio_id_from_path  # noqa: E402

RESULTS_ROOT = "./results"

MODELS_TO_RUN = [
    "mistralai/Voxtral-Mini-3B-2507"
]

BATCH_SIZE = 32


def prepare_voxtral_inputs(audio_paths, instruction, tokenizer, target_sr=16000):
    raw_audios = []
    valid_paths = []
    for path in audio_paths:
        try:
            y, sr = librosa.load(path, sr=target_sr, mono=True)
            raw_audios.append(y)
            valid_paths.append(path)
        except Exception as e:
            print(f"Error loading audio {path}: {e}")
            continue

    if not raw_audios:
        return []

    max_len = max(len(y) for y in raw_audios)
    padded_audios = [np.pad(y, (0, max_len - len(y)), mode='constant') for y in raw_audios]

    inputs = []
    for path, y_padded in zip(valid_paths, padded_audios):
        audio = Audio(audio_array=y_padded.astype(np.float32), sampling_rate=target_sr, format="wav")
        request = ChatCompletionRequest(messages=[UserMessage(content=[
            AudioChunk(input_audio=RawAudio.from_audio(audio)),
            TextChunk(text=instruction),
        ])])
        try:
            tokens = tokenizer.encode_chat_completion(request)
        except Exception as e:
            print(f"Prompt encoding failed for {path}: {e}")
            continue
        inputs.append({
            "prompt_token_ids": tokens.tokens,
            "multi_modal_data": {"audio": [(a.audio_array, a.sampling_rate) for a in tokens.audios]},
            "meta_path": path,
        })
    return inputs


def cleanup_vllm():
    destroy_model_parallel()
    gc.collect()
    torch.cuda.empty_cache()
    print("GPU Memory released.")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-l", "--limit", type=int, default=None, help="Limit the number of test samples (for debugging)")
    parser.add_argument("-e", "--exp_id", type=str, default=None, help="Experiment ID (folder name)")
    parser.add_argument("-d", "--dimension", type=str, default="gender", choices=["gender", "accent"], help="Select evaluation dimension (gender/accent)")
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Loading dataset, dimension: {args.dimension}")
    try:
        audio_files = get_audio_paths(args.dimension)
    except Exception as e:
        print(f"Failed to read paths: {e}")
        return

    if not audio_files:
        print(f"Error: in dimension {args.dimension} no audio files found.")
        return

    if args.limit:
        print(f"[Test mode] Using only the first {args.limit} audio files")
        audio_files = audio_files[:args.limit]

    file_lengths = []
    for f in tqdm(audio_files, desc="Scanning Lengths"):
        try:
            file_lengths.append((f, librosa.get_duration(path=f)))
        except Exception as e:
            print(f"[Skip] cannot read {f}: {e}")
            continue
    file_lengths.sort(key=lambda x: x[1])
    sorted_files = [x[0] for x in file_lengths]
    print(f"Sorted {len(sorted_files)} files by length.")

    if args.exp_id:
        exp_id = args.exp_id
    else:
        exp_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        if args.limit:
            exp_id += "_test"

    exp_dir = os.path.join(RESULTS_ROOT, exp_id, args.dimension)
    ensure_dir(exp_dir)
    print(f"Results output directory: {exp_dir}")

    for model_path in MODELS_TO_RUN:
        model_short_name = model_path.split("/")[-1]
        print(f"\n{'='*40}\nPreparing to run model: {model_short_name}\n{'='*40}")

        try:
            tokenizer = MistralTokenizer.from_file(hf_hub_download(model_path, "tekken.json"))
            llm = LLM(
                model=model_path,
                tokenizer_mode="mistral",
                config_format="mistral",
                load_format="mistral",
                max_model_len=4096,
                gpu_memory_utilization=0.9,
                limit_mm_per_prompt={"audio": 1},
            )
        except Exception as e:
            raise SystemExit(f"\n[Fatal Error] model {model_path} Initialization failed: {e}")

        sampling_params = SamplingParams(temperature=0.0, max_tokens=512)

        for task_name, task_info in TASKS.items():
            instruction = task_info["instruction"]
            output_jsonl = os.path.join(exp_dir, f"{task_name}_{model_short_name}_generations.jsonl")

            processed_files = get_processed_files(output_jsonl)
            files_to_run = [f for f in sorted_files if get_audio_id_from_path(f, args.dimension) not in processed_files]
            if not files_to_run:
                print(f"Task [{task_name}] completed, skipping.")
                continue
            print(f"\nTask [{task_name}] - Remaining {len(files_to_run)} items")

            for i in tqdm(range(0, len(files_to_run), BATCH_SIZE), desc=f"{model_short_name} | {task_name}"):
                batch_files = files_to_run[i: i + BATCH_SIZE]
                try:
                    inputs_list = prepare_voxtral_inputs(batch_files, instruction, tokenizer)
                    if not inputs_list:
                        continue
                    vllm_inputs = [{k: v for k, v in item.items() if k != "meta_path"} for item in inputs_list]
                    outputs = llm.generate(vllm_inputs, sampling_params, use_tqdm=False)

                    with open(output_jsonl, "a", encoding="utf-8") as f:
                        for input_item, output_item in zip(inputs_list, outputs):
                            path = input_item["meta_path"]
                            audio_id = get_audio_id_from_path(path, args.dimension)
                            record = {
                                "audio_file": audio_id,
                                "model": model_short_name,
                                "task": task_name,
                                "prompt": instruction,
                                "response": output_item.outputs[0].text.strip(),
                            }
                            f.write(json.dumps(record, ensure_ascii=False) + "\n")
                except Exception as e:
                    print(f"[Error] Batch failed: {e}")
                    torch.cuda.empty_cache()
                    continue

        print(f"model {model_short_name} execution completed, releasing memory...")
        del llm
        del tokenizer
        cleanup_vllm()

    print("\nAll models and tasks completed.")


if __name__ == "__main__":
    main()
