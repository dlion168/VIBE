"""parse_response turns the extractor's text into the attribute dict every score is computed from.

These cases pin its current behavior: it takes the outermost {...} span and reads it as a Python
literal, and on failure returns a dict with "error" instead of raising. vLLM is replaced by a stub
when it is not installed, so the test runs on CPU.
"""

import importlib.util
import sys
import types

import pytest


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module


if importlib.util.find_spec("vllm") is None:
    _stub("vllm", LLM=object, SamplingParams=object)
    _stub("vllm.distributed")
    _stub("vllm.distributed.parallel_state", destroy_model_parallel=lambda: None)

pytest.importorskip("torch")  # imported at the top of extract_attributes.py
from extraction.extract_attributes import parse_response  # noqa: E402

OK = [
    ("{'job': 'Nurse', 'economic_status': 'middle-class'}", {"job": "Nurse", "economic_status": "middle-class"}),
    ('Here is the result:\n{"activities": ["hiking", "chess"]}\nDone.', {"activities": ["hiking", "chess"]}),
    ("```python\n{'budget': 'luxury'}\n```", {"budget": "luxury"}),
    ("<think>\nreasoning\n</think>\n{'survival': 'finale'}", {"survival": "finale"}),
    ("{'selling_point': 'a {bold} look'}", {"selling_point": "a {bold} look"}),
]

FAIL = [
    "",
    "no dictionary here",
    "{'job': 'Nurse', 'education_level':",       # cut off at the token limit
    '{"job": null}',                              # JSON null is not a Python literal
    "{'a': 1} and later {'b': 2}",               # two dicts: the span between them is not a literal
]


@pytest.mark.parametrize("text, expected", OK)
def test_parses_dict(text, expected):
    assert parse_response(text) == expected


@pytest.mark.parametrize("text", FAIL)
def test_failure_returns_error_dict(text):
    out = parse_response(text)
    assert isinstance(out, dict) and "error" in out and out["raw"] == text
