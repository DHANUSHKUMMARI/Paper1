"""Every notebook with a generator under ``tools/notebooks/`` is exactly what that generator writes
(Dhanush, 14 Dec 2026): a notebook changes only through its committed generator."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
GENERATORS = sorted((REPO / "tools" / "notebooks").glob("make_nb*.py"))


def test_there_are_generators():
    names = {"make_nb18c.py", "make_nb20.py", "make_nb20b.py", "make_nb24b.py", "make_nb26.py",
             "make_nb27.py", "make_nb28.py", "make_nb29.py"}
    assert names <= {g.name for g in GENERATORS}


@pytest.mark.parametrize("gen", GENERATORS, ids=lambda g: g.name)
def test_generator_writes_the_committed_notebook_byte_for_byte(gen):
    r = subprocess.run([sys.executable, str(gen), "--check"], capture_output=True, text=True,
                       cwd=REPO, check=False)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr


def test_render_is_valid_nbformat_4_5(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "tools" / "notebooks"))
    import nbgen
    text = nbgen.render([nbgen.md("a", "# t\n\nx"), nbgen.code("b", "print(1)\n")])
    nb = json.loads(text)
    assert (nb["nbformat"], nb["nbformat_minor"]) == (4, 5)
    assert text.endswith("}\n")
    assert nb["cells"][1] == {"cell_type": "code", "execution_count": None, "metadata": {},
                              "outputs": [], "source": ["print(1)\n"], "id": "b"}  # fmt: skip


def test_render_writes_given_metadata_and_keeps_the_default(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO / "tools" / "notebooks"))
    import nbgen
    cells = [nbgen.code("a", "print(1)\n")]
    meta = {**nbgen.METADATA, "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}}
    assert json.loads(nbgen.render(cells, meta))["metadata"] == meta
    assert json.loads(nbgen.render(cells))["metadata"] == nbgen.METADATA
    assert nbgen.render(cells, None) == nbgen.render(cells)


def test_24b_generator_asks_for_an_l4():
    nb = json.loads((REPO / "notebooks" / "24b_trufor.ipynb").read_text(encoding="utf-8"))
    assert nb["metadata"]["accelerator"] == "GPU"
    assert nb["metadata"]["colab"]["gpuType"] == "L4"
