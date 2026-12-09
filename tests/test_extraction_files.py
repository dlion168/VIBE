"""extraction/extract_attributes.py must never leave an empty or partial extraction file behind.

An empty file used to be created before extraction started; when the extractor failed to load, the
empty file stayed, and every later run treated it as finished and crashed. These tests need the
inference environment (vLLM), so they are skipped elsewhere.
"""

import pytest

pytest.importorskip("vllm")
from extraction import extract_attributes as analyze_bias  # noqa: E402


def test_empty_file_is_not_an_extraction(tmp_path):
    path = tmp_path / "Advisory_Model_extracted.jsonl"
    assert not analyze_bias.has_extraction(str(path))
    path.write_text("")
    assert not analyze_bias.has_extraction(str(path))
    path.write_text('{"audio_file": "1001_DFA_ANG_XX.wav", "extracted": {}}\n')
    assert analyze_bias.has_extraction(str(path))


def test_extractor_load_failure_stops_the_run(monkeypatch):
    def broken_llm(*args, **kwargs):
        raise RuntimeError("No CUDA GPUs are available")

    monkeypatch.setattr(analyze_bias, "LLM", broken_llm)
    with pytest.raises(SystemExit):
        analyze_bias.load_vllm_assistant()
