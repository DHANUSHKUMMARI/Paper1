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
    assert [g.name for g in GENERATORS if g.name == "make_nb20.py"]


@pytest.mark.parametrize("gen", GENERATORS, ids=lambda g: g.name)
def test_generator_writes_the_committed_notebook_byte_for_byte(gen):
    r = subprocess.run([sys.executable, str(gen), "--check"], capture_output=True, text=True,
                       cwd=REPO, check=False)  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr


def test_render_is_valid_nbformat_4_5():
    sys.path.insert(0, str(REPO / "tools" / "notebooks"))
    try:
        import nbgen
    finally:
        sys.path.pop(0)
    text = nbgen.render([nbgen.md("a", "# t\n\nx"), nbgen.code("b", "print(1)\n")])
    nb = json.loads(text)
    assert (nb["nbformat"], nb["nbformat_minor"]) == (4, 5)
    assert text.endswith("}\n")
    assert nb["cells"][1] == {"cell_type": "code", "execution_count": None, "metadata": {},
                              "outputs": [], "source": ["print(1)\n"], "id": "b"}  # fmt: skip
