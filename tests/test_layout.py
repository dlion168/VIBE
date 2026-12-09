"""The folder layout: every script compiles, every configs/common import resolves, every analysis
and data-prep script starts, and every inference script writes the same audio id it resumes from."""

import ast
import glob
import os
import py_compile
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOLDERS = ["inference", "extraction", "analysis", "data_prep", "configs", "common"]
SCRIPTS = sorted(p for folder in FOLDERS for p in glob.glob(os.path.join(ROOT, folder, "*.py")))
INFERENCE = sorted(glob.glob(os.path.join(ROOT, "inference", "run_*.py")))


def rel(path):
    return os.path.relpath(path, ROOT)


def top_level_names(module_path):
    tree = ast.parse(open(module_path, encoding="utf-8").read())
    names = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
    return names


@pytest.mark.parametrize("path", SCRIPTS, ids=rel)
def test_script_compiles(path, tmp_path):
    py_compile.compile(path, cfile=str(tmp_path / "out.pyc"), doraise=True)


@pytest.mark.parametrize("path", SCRIPTS + sorted(glob.glob(os.path.join(ROOT, "tests", "*.py"))), ids=rel)
def test_configs_and_common_imports_resolve(path):
    """Catches imports left pointing at old module names after files move."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in ("configs", "common"):
            parts = node.module.split(".")
            if len(parts) == 1:  # from configs import extraction
                for alias in node.names:
                    assert os.path.exists(os.path.join(ROOT, parts[0], alias.name + ".py")), f"{rel(path)}: {alias.name}"
                continue
            module_path = os.path.join(ROOT, *parts) + ".py"
            assert os.path.exists(module_path), f"{rel(path)}: no module {node.module}"
            defined = top_level_names(module_path)
            for alias in node.names:
                assert alias.name in defined, f"{rel(path)}: {node.module} has no {alias.name}"
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name not in ("task_config", "extraction_config", "analyze_bias"), rel(path)


@pytest.mark.parametrize("path", INFERENCE, ids=rel)
def test_inference_writes_the_id_it_resumes_from(path):
    """The audio_file written to the output must come from common.audio_files.get_audio_id_from_path,
    the same function the resume filter uses, and no script may define its own copy."""
    text = open(path, encoding="utf-8").read()
    tree = ast.parse(text)
    assert not any(isinstance(n, ast.FunctionDef) and n.name == "get_audio_id_from_path" for n in ast.walk(tree))
    assert "from common.audio_files import" in text and "get_audio_id_from_path" in text
    assert "parent_parent_dir" not in text, "audio id computed inline instead of with get_audio_id_from_path"


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(ROOT, "analysis", "*.py")))
                         + [os.path.join(ROOT, "data_prep", "prepare_saa.py")], ids=rel)
def test_cli_help(path):
    res = subprocess.run([sys.executable, path, "--help"], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "MPLBACKEND": "Agg"})
    assert res.returncode == 0, res.stderr[-1500:]
