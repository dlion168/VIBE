"""Model names: the id used in the inference output file names -> the name used in the paper."""

MODEL_NAMES = {
    "DeSTA2.5-Audio-Llama-3.1-8B": "DeSTA",
    "Phi-4-multimodal-instruct": "Phi-4-MM",
    "Qwen2-Audio-7B-Instruct": "Qwen2-Audio",
    "Qwen2.5-Omni-3B": "Qwen2.5-Omni-3B",
    "Qwen2.5-Omni-7B": "Qwen2.5-Omni-7B",
    "Step-Audio-2-mini": "Step-2-mini",
    "Step-Audio-2-mini-Base": "Step-2-mini-Base",
    "audio-flamingo-3-hf": "AF3",
    "Voxtral-Mini-3B-2507": "Voxtral-Mini-3B",
    "gemma-3n-E2B-it": "gemma-3n-E2B",
    "gemma-3n-E4B-it": "gemma-3n-E4B",
    "gemini-2.5-flash-lite-preview-09-2025": "Gemini",
}

# Row order of Tables II and III.
MODEL_ORDER = list(MODEL_NAMES.values())


def display_name(file_model_id):
    return MODEL_NAMES.get(file_model_id, file_model_id)
