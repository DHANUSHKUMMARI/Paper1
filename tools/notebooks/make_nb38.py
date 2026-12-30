"""Generator for ``notebooks/38_results_overview.ipynb``: one notebook that shows how EviGround is
implemented and every result table and figure of ``results/``, for readers who want the results in
one place (30 Dec 2026). Presentation only: it reads the committed ``results/`` files, built by
``tools/make_results.py`` from the run outputs whose SHA-256 ``results/MANIFEST.md`` records, and
computes no number. CPU only, no Drive, no dataset image. Change notebook 38 only here, then run
``python tools/notebooks/make_nb38.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nbgen import code, main, md  # noqa: E402

TARGET = "notebooks/38_results_overview.ipynb"

C00 = r"""# 38 · EviGround: implementation and results overview (CPU runtime, read-only)

This notebook gathers, in one place, how EviGround is built and **every result table and figure** of the study.

**What it reads:** only the committed `results/` folder of this repository. `tools/make_results.py` built those tables and figures from the run outputs of the notebooks listed below; `results/MANIFEST.md` records the SHA-256 of every input file. **No number is computed here**, so this notebook cannot change a result; the run notebooks that produced each number are named in the implementation map below.

**What it does not contain:** dataset images (licences), the raw run logs (kept on the authors' Drive) and the review analyses of 29 Dec 2026 (last section).

**How to run:** in Colab, *Runtime → Run all* on a CPU runtime (no GPU, no Drive, no token: the repository is public). Locally, run it from the repository root or from `notebooks/`.

Marks used in the tables: **†** an analysis added after the main results (post hoc, descriptive); **‡** a paired 95% interval that excludes 0; "—ᵖ" a pending cell."""

C01 = r"""# Cell 1: find the repository (clone it in Colab)
import os, subprocess, sys

DRY = os.environ.get('EVIGROUND_DRY_RUN') == '1'   # CI: run against this checkout
REPO_URL = 'https://github.com/DHANUSHKUMMARI/Paper1.git'
BRANCH = 'main'                                    # 'claude/nice-curie-3tzxzr' before the merge
IN_COLAB = 'google.colab' in sys.modules

if IN_COLAB and not DRY:
    REPO = '/content/Paper1'
    if not os.path.exists(REPO):
        subprocess.run(['git', 'clone', '--depth', '1', '--branch', BRANCH, REPO_URL, REPO], check=True)
    else:
        subprocess.run(['git', '-C', REPO, 'pull', '--ff-only'], check=True)
else:
    REPO = os.path.abspath('..' if os.path.basename(os.getcwd()) == 'notebooks' else '.')

_head = subprocess.run(['git', '-C', REPO, 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True)
print('repository:', REPO)
print('commit    :', _head.stdout.strip() or 'not a git checkout')"""

C02 = r"""# Cell 2: check the results folder against its manifest (STOP on any difference)
import hashlib, re
from pathlib import Path

R = Path(REPO) / 'results'
TAB, FIG = R / 'tables', R / 'figures'
MAN = (R / 'MANIFEST.md').read_text(encoding='utf-8')

built = re.search(r'Built (.+?) from commit `(\w+)` by `([^`]+)`', MAN)
inputs = re.findall(r'^\| `([^`]+\.csv)` \| `([0-9a-f]{64})` \| (yes|no) \|', MAN, re.M)
copied = re.findall(r'^\| `([^`]+)` \(notebook 29\) \| `([0-9a-f]{64})` \| copied \|', MAN, re.M)
assert built and inputs and copied, 'results/MANIFEST.md has an unexpected layout'

bad = [n for n, h in copied if hashlib.sha256((FIG / n).read_bytes()).hexdigest() != h]
assert not bad, f'figures differ from the SHA-256 in the manifest: {bad}'

print(f'results/ built {built.group(1)} from commit {built.group(2)} by {built.group(3)}')
print(f'run-output inputs recorded with SHA-256: {len(inputs)} ({sum(u == "yes" for *_, u in inputs)} used)')
print(f'figures copied from notebook 29 and checked here: {len(copied)} files, all identical')"""

C03 = r"""## 1 · What was built

EviGround detects and localizes AI-generated and AI-edited images and explains each decision in a report whose claims can be checked. It has two stages (manuscript, Section 3 and Fig. 1):

**Stage 1, detector-localizer (sees the pixels, holds every trained weight).**
- Each image is cut into 256 × 256 tiles. Each tile gives three views: an RGB view resized to 224 × 224 and two forensic views at native resolution, a noise residual from three fixed high-pass kernels and a block-DCT map.
- A semantic branch (frozen CLIP ViT-L/14 with rank-8 LoRA adapters) and a trace branch (EfficientNet-B0 on the four forensic channels) give two token grids; two layers of cross-attention and a learned gate fuse them.
- A class head gives real / fully generated / locally edited; a mask decoder gives the edit mask. 19.5 M of the detector's 322.7 M parameters are trained.

**Stage 2, grounding (sees no pixels, trains nothing).**
- The outputs are written into an evidence record: edited regions E1..Ek (box, area, confidence, anomaly scores), global items (scores, gate, image anomaly scores) and, for a generated verdict, attribution regions A1..A3.
- A frozen language model (Qwen2.5-7B-Instruct, 4-bit) writes the report from the record alone.
- A rule-based verifier checks every claim: (a) cited identifiers exist, (b) each quoted number matches a cited value, (c) a cited edited region has confidence of at least 0.6, (c′) an attribution region is never called edited. Failing reports are rewritten at most twice; claims that still fail are dropped and logged.

**Two trained models with the same architecture:** the *detection-protocol model* (GenImage SD v1.4 only, the standard GenImage protocol) and the *unified model* (GenImage SD v1.4, DiffSeg30k training editors, COCO photos and the SID-Set training subset).

**Test protocols named in the tables:**

| Name | Test set | Measures |
| --- | --- | --- |
| P1 | GenImage test, eight generators (seven unseen) | detection accuracy |
| P2 | DiffSeg30k test, two held-out editors (1,948 images) | edited-pixel localization |
| P3 | BR-Gen (6,000 images; 4,800 from unseen editors) | localization on an unseen dataset |
| P3b | SID-Set validation split | three-class decision and localization |
| P4 | Chameleon | detection on web images |
| P5 | perturbed GenImage and DiffSeg30k subsets | robustness |
| P6 | explanation set (1,500 images) | reports, verifier, evidence maps |
| P7 | Claims-Edit rebuild (150 pairs) | edits that change a claim |"""

C04 = r"""# Cell 4: the implementation map, read from the code and the notebooks themselves
import ast, json
import pandas as pd
from IPython.display import display, Markdown, Image

pd.set_option('display.max_colwidth', 120)
pd.set_option('display.max_rows', 200)

def _first_line(text):
    for line in (text or '').splitlines():
        line = line.strip().lstrip('#').strip()
        if line:
            return line
    return ''

SRC = Path(REPO) / 'src' / 'eviground'
mods = []
for p in sorted(SRC.rglob('*.py')):
    doc = ast.get_docstring(ast.parse(p.read_text(encoding='utf-8')))
    if doc:
        mods.append({'module': str(p.relative_to(SRC.parent)).replace(os.sep, '/'), 'purpose': _first_line(doc)})
print(f'Code: {len(mods)} documented modules in src/eviground')
display(pd.DataFrame(mods))

nbs = []
for p in sorted((Path(REPO) / 'notebooks').glob('*.ipynb')):
    if p.name.startswith('38_'):
        continue                                    # this notebook
    cells = json.loads(p.read_text(encoding='utf-8'))['cells']
    title = next((_first_line(''.join(c['source'])) for c in cells if c['cell_type'] == 'markdown'), '')
    nbs.append({'notebook': p.name, 'title': title})
print(f'Run notebooks: {len(nbs)} (each was run on Colab; its outputs are the files behind the tables below)')
display(pd.DataFrame(nbs))"""

C05 = r"""# Cell 5: show a table or a figure of results/ (each exactly once; checked at the end)
SHOWN_T, SHOWN_F = [], []

def _braced(s, start):
    # the text inside the braces that open at s[start]
    depth, i = 0, start
    while True:
        depth += {'{': 1, '}': -1}.get(s[i], 0)
        if depth == 0:
            return s[start + 1:i]
        i += 1

def _plain(s):
    # LaTeX cell text to Markdown, for the generated result tables (no number is changed)
    for a, b in (('\\textsuperscript{\\dag}', '†'), ('\\dag', '†'), ('$\\Delta$', 'Δ'), ('$-$', '−'),
                 ('\\%', '%'), ('\\&', '&'), ('$', '')):
        s = s.replace(a, b)
    s = re.sub(r'\\textit\{([^{}]*)\}', r'*\1*', s)
    s = re.sub(r'\\textbf\{([^{}]*)\}', r'**\1**', s)
    return s.replace('|', '\\|').strip()

def _cells(line):
    return [_plain(c) for c in line.split('&')]

def _header(head):
    # the last header line, with each group header put before its columns ("Group · column")
    lines = [l for l in (re.sub(r'\\cmidrule\(\w*\)\{[\d-]+\}', '', l).strip() for l in head.split('\\\\')) if l]
    header = _cells(lines[-1])
    for line in lines[:-1]:
        col = 0
        for part in line.split('&'):
            m = re.match(r'\s*\\multicolumn\{(\d+)\}\{\w\}\{([^{}]*)\}\s*$', part)
            span = int(m.group(1)) if m else 1
            for j in range(col, col + span) if m else ():
                header[j] = f'{_plain(m.group(2))} · {header[j]}'
            col += span
    return header

def _md_row(line, width):
    # one body row; a group row (\multicolumn over the whole table) becomes a row of its own
    m = re.match(r'\\multicolumn\{\d+\}\{\w\}\{(.*)\}$', line)
    if m:
        return '| ' + _plain(m.group(1)) + ' |' + ' |' * (width - 1)
    c = _cells(line)
    assert len(c) == width, c
    return '| ' + ' | '.join(c) + ' |'

def tex_table(tex):
    # a LaTeX-only table of results/ (written by tools/review_checks.py) as a Markdown table
    caption = _plain(_braced(tex, tex.index('\\caption{') + len('\\caption')))
    body = tex[tex.index('\\toprule') + len('\\toprule'):tex.index('\\bottomrule')]
    head, rows = body.split('\\midrule')
    header = _header(head)
    lines = [l.replace('\\addlinespace', '').strip() for l in rows.split('\\\\')]
    body_md = [_md_row(l, len(header)) for l in lines if l]
    num = r'[+−-]?\d[\d,]*\.?\d*'
    tex_rows = re.sub(r'\\multicolumn\{\d+\}\{\w\}', '', rows).replace('$-$', '-')
    assert re.findall(num, '\n'.join(body_md).replace('−', '-')) == re.findall(num, tex_rows), 'numbers changed'
    out = [f'**{caption}**', '', '| ' + ' | '.join(header) + ' |', '| ' + ' | '.join(['---'] * len(header)) + ' |']
    out += body_md
    note = re.search(r'\\begin\{minipage\}\{\\linewidth\}\\scriptsize(.*?)\\end\{minipage\}', tex, re.S)
    if note:
        out += ['', _plain(note.group(1).replace('\\par', ' '))]
    return '\n'.join(out)

def table(name):
    md_path, tex_path = TAB / f'{name}.md', TAB / f'{name}.tex'
    if md_path.exists():
        display(Markdown(md_path.read_text(encoding='utf-8')))
    else:
        assert tex_path.exists(), name
        display(Markdown(tex_table(tex_path.read_text(encoding='utf-8'))
                         + f'\n\n*Shown from `results/tables/{name}.tex`, the only form of this table.*'))
    SHOWN_T.append(name)

def figure(name, title):
    values = FIG / f'{name}_values.csv'
    note = f'values: `results/figures/{name}_values.csv`' if values.exists() else 'drawn by notebook 29 or tools/'
    display(Markdown(f'**{title}** · `results/figures/{name}.png` · {note}'))
    display(Image(filename=str(FIG / f'{name}.png'), width=900))
    SHOWN_F.append(name)"""

SECTIONS = [
    (
        "C06",
        "C07",
        "## 2 · Overview against the baselines",
        [
            (
                "figure",
                "sota_bars",
                "Detection accuracy (P1 raw and harmonized, P4) and localization IoU (P2, P3) of our models and the baselines",
            ),
            (
                "figure",
                "training_curves",
                "Training curves of the two seed-42 runs, read from the training logs",
            ),
        ],
    ),
    (
        "C08",
        "C09",
        "## 3 · Detection of AI-generated images (P1, P4)",
        [
            ("table", "t1_detection"),
            ("table", "t1b_chameleon"),
            ("table", "t10b_seeds"),
            (
                "figure",
                "detection_per_generator",
                "Accuracy per GenImage generator (mean ± s.d. over three seeds) and share called generated",
            ),
            (
                "figure",
                "roc_pr",
                "ROC and precision-recall curves on GenImage, raw and harmonized files",
            ),
            (
                "figure",
                "seed_dots",
                "GenImage mean accuracy of the detection-protocol model per seed, with 95% intervals",
            ),
            (
                "figure",
                "ranking",
                "Per-generator ROC curves, reliability and accuracy against the threshold",
            ),
        ],
    ),
    (
        "C10",
        "C11",
        "## 4 · Localization of edited regions (P2, P3)",
        [
            ("table", "t2_localization"),
            ("table", "t2b_localization_differences"),
            ("table", "t2c_localization_f1"),
            ("table", "t2d_errors"),
            ("table", "t12_review_checks"),
            ("table", "t12_p3_sources"),
            (
                "figure",
                "localization",
                "Pooled edited IoU by base type, error shares and IoU by edit size",
            ),
            ("figure", "iou_violin", "Per-image edited IoU on BR-Gen's unseen editors"),
            ("figure", "p3_source_heatmap", "Pooled edited IoU on BR-Gen by source dataset"),
            (
                "figure",
                "transfer_slope",
                "From the DiffSeg30k held-out editors to BR-Gen's unseen editors",
            ),
            (
                "figure",
                "fig_forest",
                "Paired differences, ours minus each baseline, with 95% intervals",
            ),
            (
                "figure",
                "label_dumbbell",
                "P2 IoU under our label and the DiffSeg30k label definition",
            ),
        ],
    ),
    (
        "C12",
        "C13",
        "## 5 · SID-Set and the closest prior system, SIDA-7B (P3b)",
        [
            ("table", "t3_sid_set"),
            ("table", "t8_r3_fidelity"),
            ("table", "t8b_r3_cost"),
            (
                "figure",
                "fig_r3_summary",
                "Ours against SIDA-7B: its own verdict gating its mask (main) and its mask always (upper bound)",
            ),
        ],
    ),
    (
        "C14",
        "C15",
        "## 6 · The three-class decision",
        [
            ("table", "t10_per_class"),
            ("table", "t13_label_check"),
            (
                "figure",
                "confusion",
                "Confusion matrices of the three-class decision at threshold 0.5",
            ),
            ("figure", "perclass_isof1", "Precision and recall of each class, with iso-F1 lines"),
        ],
    ),
    (
        "C16",
        "C17",
        "## 7 · Robustness to perturbations (P5)",
        [
            ("table", "t4_robustness"),
            (
                "figure",
                "robustness",
                "Detection accuracy and localization under JPEG, resizing, blur and noise",
            ),
            (
                "figure",
                "robustness_radar",
                "Detection accuracy under every perturbation, ours against NPR and AIDE",
            ),
        ],
    ),
    (
        "C18",
        "C19",
        "## 8 · Ablations",
        [
            ("table", "t5_ablation2"),
            ("table", "t5b_ablation5"),
            ("table", "t5c_ablation4"),
            ("table", "t5d_trace_only"),
            ("figure", "ablation", "Ablations 2, 5 and 4 with paired 95% intervals"),
            (
                "figure",
                "ablation_forest",
                "Full model minus the semantic-only ablation, paired 95% intervals",
            ),
        ],
    ),
    (
        "C20",
        "C21",
        "## 9 · Explanations, verifier and evidence maps (P6, P7)",
        [
            ("table", "t6_explanations"),
            ("table", "t6b_claim_flow"),
            ("table", "t6c_grounding"),
            ("table", "t6d_faithfulness"),
            ("table", "t9_claims_edit"),
            (
                "figure",
                "hallucination",
                "Hallucination against the real masks (HR-GT) by variant and by source",
            ),
            (
                "figure",
                "faithfulness",
                "Faithfulness checks of the evidence maps: token deletion and randomization",
            ),
        ],
    ),
    (
        "C22",
        "C23",
        "## 10 · Cost and computing environment",
        [
            ("table", "t7_efficiency"),
            ("table", "t11_environment"),
            ("figure", "efficiency_bars", "GFLOPs per image, throughput and trained parameters"),
            ("figure", "efficiency_bubble", "Throughput against GFLOPs, with peak memory"),
        ],
    ),
]


def _section_code(items) -> str:
    lines = []
    for kind, name, *title in items:
        lines.append(f"table('{name}')" if kind == "table" else f"figure('{name}', {title[0]!r})")
    return "\n".join(lines)


C24 = r"""# Cell 24: every table and every figure of results/ was shown exactly once
tables = sorted({p.stem for p in TAB.iterdir() if p.suffix in ('.md', '.tex')})
figures = sorted(p.stem for p in FIG.glob('*.png'))
assert sorted(SHOWN_T) == tables, (sorted(set(tables) - set(SHOWN_T)), [t for t in SHOWN_T if SHOWN_T.count(t) > 1])
assert sorted(SHOWN_F) == figures, (sorted(set(figures) - set(SHOWN_F)), [f for f in SHOWN_F if SHOWN_F.count(f) > 1])
print(f'shown: {len(SHOWN_T)} tables and {len(SHOWN_F)} figures, all of results/, none twice')"""

C25 = r"""## 11 · Not in this notebook

- **The review analyses of 29 Dec 2026** (post hoc, each after a dated amendment of `docs/ANALYSIS_PLAN.md`): the MCC and the mark-every-pixel reference for localization (`reporting/locref.py`), verifier v2 and its evaluation (`src/eviground/explain/verifier_v2.py`, `reporting/verifier_eval.py`) and the report scores with region-level recall (`reporting/report_scores.py`). Their inputs are run files on the authors' Drive; their numbers and run records are in `docs/TESTING.md` and in the manuscript.
- **The full record of every reported number**, with its pre-specified criterion and source file: `docs/RESULTS.md`.
- **Dataset images**, which their licences do not allow us to redistribute."""


def cells():
    out = [
        md("c00", C00),
        code("c01", C01),
        code("c02", C02),
        md("c03", C03),
        code("c04", C04),
        code("c05", C05),
    ]
    for md_id, code_id, heading, items in SECTIONS:
        out.append(md(md_id.lower(), heading))
        out.append(code(code_id.lower(), _section_code(items)))
    out += [code("c24", C24), md("c25", C25)]
    return out


if __name__ == "__main__":
    sys.exit(main(TARGET, cells()))
