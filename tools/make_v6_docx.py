"""Word version of manuscript v6 (27 Dec 2026), built from the LaTeX source and its compiled .aux.

pandoc converts LaTeX to Word but does not number figures, tables or equations, does not resolve
``\\ref``/``\\nameref``/``\\cite`` and cannot draw TikZ or algorithms. This tool fills those gaps
so the Word file matches the PDF:

* figure, table and equation numbers, section names and citation numbers come from the ``.aux``
  file of a LaTeX build of the same source (citations as superscripts, ranges as 1-3);
* TikZ pictures and algorithms are rendered by pdflatex and inserted as 300-dpi images; figure
  PDFs become 300-dpi PNG; tables stay editable Word tables with three horizontal rules;
* equations become native Word equations, each numbered on the right;
* styles follow the reference paper: serif body, bold sans-serif headings, captions "Fig. n" and
  "Table n".

    python tools/make_v6_docx.py --aux <build>/eviground_v6.aux --out <folder>/EviGround_v6.docx

The Word file is a deliverable, never committed (the repository does not track Office files).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V6 = ROOT / "paper" / "v6"
TEX = V6 / "eviground_v6.tex"


def checked_path(path: Path, roots: Sequence[Path]) -> Path:
    real = os.path.realpath(path)
    for root in roots:
        top = os.path.realpath(root)
        if real == top or real.startswith(top + os.sep):
            return Path(real)
    raise SystemExit(f"{path}: outside the allowed folders {[str(r) for r in roots]}")


# ----------------------------------------------------------------------------- aux
def read_aux(aux: Path) -> tuple[dict[str, tuple[str, str]], dict[str, str]]:
    """label -> (number, title) and citation key -> number."""
    labels: dict[str, tuple[str, str]] = {}
    cites: dict[str, str] = {}
    for line in aux.read_text(encoding="utf-8", errors="ignore").splitlines():
        m = re.match(
            r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{[^}]*\}\{(.*)\}\{[^}]*\}\{[^}]*\}\}$", line
        )
        if m:
            labels[m.group(1)] = (m.group(2), m.group(3))
        m = re.match(r"\\bibcite\{([^}]+)\}\{\{?(\d+)", line)
        if m:
            cites[m.group(1)] = m.group(2)
    return labels, cites


def braced(s: str, i: int) -> tuple[str, int]:
    """The brace group opening at ``s[i] == '{'`` and the index after it."""
    depth, j = 0, i
    while j < len(s):
        if s[j] == "{" and (j == 0 or s[j - 1] != "\\"):
            depth += 1
        elif s[j] == "}" and s[j - 1] != "\\":
            depth -= 1
            if depth == 0:
                return s[i + 1 : j], j + 1
        j += 1
    raise ValueError("unbalanced braces")


def strip_comments(text: str) -> str:
    out = []
    for line in text.split("\n"):
        if line.lstrip().startswith("%"):
            continue
        out.append(re.sub(r"(?<!\\)%.*$", "", line))
    return "\n".join(out)


def compress(nums: list[int]) -> str:
    nums = sorted(set(nums))
    parts, a = [], 0
    while a < len(nums):
        b = a
        while b + 1 < len(nums) and nums[b + 1] == nums[b] + 1:
            b += 1
        parts.append(str(nums[a]) if b == a else (f"{nums[a]},{nums[b]}" if b == a + 1
                                                    else f"{nums[a]}-{nums[b]}"))  # fmt: skip
        a = b + 1
    return ",".join(parts)


# ----------------------------------------------------------------------------- render
RENDER_PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[paperwidth=8.5in,paperheight=20in,margin=0.3in]{geometry}
\usepackage{amsmath,amssymb,amsfonts,graphicx,xcolor,booktabs,array,adjustbox,tikz}
\usepackage{algorithm,algorithmicx,algpseudocode}
\usetikzlibrary{positioning,arrows.meta,fit,backgrounds,calc,shapes.geometric}
\definecolor{vBlue}{HTML}{0077BB}\definecolor{vSky}{HTML}{33BBEE}\definecolor{vTeal}{HTML}{009988}
\definecolor{vOrange}{HTML}{EE7733}\definecolor{vRose}{HTML}{EE3377}\definecolor{vPurple}{HTML}{AA3377}
\definecolor{vAmber}{HTML}{FFC83D}\definecolor{vNavy}{HTML}{1D3557}
\pagestyle{empty}
\begin{document}
"""


def render_blocks(blocks: list[str], labels: dict, media: Path) -> list[Path]:
    """Each block (a TikZ figure body or an algorithm) on its own page -> cropped 300-dpi PNG."""
    from PIL import Image

    with tempfile.TemporaryDirectory() as tmp:
        tex = RENDER_PREAMBLE
        for b in blocks:
            b = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({labels.get(m.group(1), ('?',))[0]})", b)
            b = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels.get(m.group(1), ("?",))[0], b)
            b = re.sub(r"\\caption\{", r"\\caption*{", b) if "algorithm" in b else b
            tex += b + "\n\\clearpage\n"
        tex += "\\end{document}\n"
        (Path(tmp) / "r.tex").write_text(tex, encoding="utf-8")
        for _ in range(2):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "r.tex"], cwd=tmp,
                           capture_output=True, check=False)  # fmt: skip
        pdf = Path(tmp) / "r.pdf"
        if not pdf.is_file():
            raise SystemExit("STOP: the TikZ/algorithm blocks did not compile")
        subprocess.run(
            ["pdftoppm", "-r", "300", "-png", str(pdf), str(Path(tmp) / "p")], check=True
        )
        pages = sorted(Path(tmp).glob("p-*.png"))
        if len(pages) != len(blocks):
            raise SystemExit(f"STOP: {len(blocks)} blocks gave {len(pages)} pages")
        out = []
        for k, page in enumerate(pages):
            im = Image.open(page).convert("RGB")
            box = Image.eval(im, lambda v: 255 - v).getbbox()
            dst = media / f"block{k + 1}.png"
            im.crop(box).save(dst, dpi=(300, 300))
            out.append(dst)
        return out


def pdf_to_png(pdf: Path, media: Path) -> Path:
    dst = media / f"{pdf.stem}.png"
    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", str(pdf),
                    str(dst.with_suffix(""))], check=True)  # fmt: skip
    return dst


# ----------------------------------------------------------------------------- flatten
def table_text(name: str) -> str:
    return strip_comments((V6 / "tables" / f"{name}.tex").read_text(encoding="utf-8"))


def flatten(src: str, labels: dict, cites: dict, media: Path) -> tuple[str, dict]:
    pre, body = src.split(r"\begin{document}", 1)
    body = body.split(r"\end{document}", 1)[0]
    body = strip_comments(body)
    body = re.sub(r"\\restable\{([^}]+)\}", lambda m: table_text(m.group(1)), body)

    meta: dict[str, str] = {}
    t = body.index(r"\title")
    meta["title"], end = braced(body, body.index("{", body.index("]", t)))
    authors = []
    for m in re.finditer(r"\\author\*?\[[^\]]*\]\{\\fnm\{([^}]*)\} \\sur\{([^}]*)\}\}", body):
        authors.append(f"{m.group(1)} {m.group(2)}")
    meta["author"] = ", ".join(authors)
    aff = re.search(r"\\affil\*?\[[^\]]*\]\{(.*)\}\n", body).group(1)
    aff = re.sub(r"\\(orgdiv|orgname|orgaddress|city|state|country)\{", "", aff).replace("}", "")
    meta["affiliation"] = aff
    a = body.index(r"\abstract{")
    meta["abstract"], _ = braced(body, a + len(r"\abstract"))
    k = body.index(r"\keywords{")
    meta["keywords"], _ = braced(body, k + len(r"\keywords"))
    body = body[body.index(r"\maketitle") + len(r"\maketitle") :]

    # floats drawn by LaTeX: TikZ figures and algorithms -> images, caption kept as text
    blocks, spans = [], []
    for m in re.finditer(r"\\begin\{(figure|algorithm)\}(.*?)\\end\{\1\}", body, re.S):
        if m.group(1) == "algorithm" or "tikzpicture" in m.group(2):
            inner = m.group(2)
            draw = re.sub(r"\\caption\{.*?\}\\label\{[^}]+\}", "", inner, flags=re.S)
            draw = re.sub(r"\\IfFileExists\{[^}]*\}\{[^}]*\}\{%?", "", draw)
            if m.group(1) == "algorithm":
                draw = "\\begin{algorithm}[h]" + inner + "\\end{algorithm}"
            blocks.append(draw)
            spans.append(m)
    images = render_blocks(blocks, labels, media) if blocks else []
    for m, img in reversed(list(zip(spans, images, strict=True))):
        lab = re.search(r"\\label\{([^}]+)\}", m.group(2)).group(1)
        cap = re.search(r"\\caption\{", m.group(2))
        caption, _ = braced(m.group(2), cap.end() - 1)
        kind = "Algorithm" if m.group(1) == "algorithm" else "Fig."
        graphic = f"\\includegraphics[width=6.3in]{{{img.name}}}"
        label = f"{kind} {labels[lab][0]}."
        new = f"\\begin{{figure}}\\centering{graphic}\\caption{{{label} {caption}}}\\end{{figure}}"
        body = body[: m.start()] + new + body[m.end() :]

    # remaining figures: PDF -> PNG, numbered captions
    def fig(m: re.Match) -> str:
        inner = m.group(1)
        g = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", inner)
        if g and g.group(1).endswith(".pdf"):
            png = pdf_to_png(V6 / g.group(1), media)
            inner = inner.replace(g.group(0), f"\\includegraphics[width=6.3in]{{{png.name}}}")
        lab = re.search(r"\\label\{([^}]+)\}", inner)
        cap = re.search(r"\\caption\{", inner)
        if lab and cap and not inner[cap.end() :].startswith(("Fig.", "Algorithm")):
            inner = inner[: cap.end()] + f"Fig. {labels[lab.group(1)][0]}. " + inner[cap.end() :]
        return "\\begin{figure}" + inner + "\\end{figure}"

    body = re.sub(r"\\begin\{figure\}(.*?)\\end\{figure\}", fig, body, flags=re.S)

    def tab(m: re.Match) -> str:
        inner = m.group(1)
        lab = re.search(r"\\label\{([^}]+)\}", inner)
        cap = re.search(r"\\caption\{", inner)
        if lab and cap:
            inner = inner[: cap.end()] + f"Table {labels[lab.group(1)][0]}. " + inner[cap.end() :]
        return "\\begin{table}" + inner + "\\end{table}"

    body = re.sub(r"\\begin\{table\}(.*?)\\end\{table\}", tab, body, flags=re.S)

    # equations: numbered on the right, labels removed
    count = [0]

    def eq(m: re.Match) -> str:
        count[0] += 1
        inner = re.sub(r"\\label\{[^}]+\}", "", m.group(1)).strip()
        return f"\n$$ {inner} \\qquad ({count[0]}) $$\n"

    body = re.sub(r"\\begin\{equation\}(.*?)\\end\{equation\}", eq, body, flags=re.S)
    # Word sizes delimiters itself; pandoc's math reader mishandles \Bigl, \bigl| and \ast
    body = re.sub(r"\\(?:Bigg|bigg|Big|big)l\b", r"\\left", body)
    body = re.sub(r"\\(?:Bigg|bigg|Big|big)r\b", r"\\right", body)
    body = re.sub(r"\\ast\b", "*", body)

    # references, section names, citations
    def cite(m: re.Match) -> str:
        nums = [int(cites[k.strip()]) for k in m.group(1).split(",") if k.strip()]
        return f"\\textsuperscript{{{compress(nums)}}}"

    body = re.sub(r"\\cite[pt]?\{([^}]*)\}", cite, body)
    body = re.sub(r"\\nameref\{([^}]+)\}", lambda m: labels[m.group(1)][1], body)
    body = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({labels[m.group(1)][0]})", body)
    body = re.sub(r"\\ref\{([^}]+)\}", lambda m: labels[m.group(1)][0], body)

    # commands pandoc does not know
    body = re.sub(r"\\begin\{adjustbox\}\{[^}]*\}|\\end\{adjustbox\}", "", body)
    body = re.sub(r"\\begin\{minipage\}(\[[^\]]*\])?\{[^}]*\}|\\end\{minipage\}", "", body)
    body = re.sub(r"\\(scriptsize|footnotesize|small|centering|FloatBarrier|backmatter|sloppy"
                  r"|raggedright|par\\smallskip|smallskip|noindent)\b", "", body)  # fmt: skip
    body = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}|\\addlinespace(\[[^\]]*\])?", "", body)
    body = re.sub(r"\\newline", " ", body)
    body = re.sub(r"\\mbox\{([^{}]*)\}", r"\1", body)
    body = re.sub(r"\\PENDING\{([^}]*)\}", r"\\textbf{[PENDING: \1]}", body)
    body = body.replace(r"\yes", "✓").replace(r"\no", "×")
    body = re.sub(r"\\bmhead\{([^}]*)\}", r"\\subsection*{\1}", body)
    body = re.sub(r"\\item\[([^\]]*)\]", r"\\item \1 ", body)
    body = re.sub(r"\\multicolumn\{(\d+)\}\{(?:[^{}]|\{[^{}]*\})*\}", r"\\multicolumn{\1}{l}", body)
    body = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", body)
    body = re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}",  # a blank line ends pandoc's table
                  lambda m: re.sub(r"\n\s*\n", "\n", m.group(0)), body, flags=re.S)  # fmt: skip
    body = re.sub(r"\\begin\{tabular\}\[b\]\{(?:@\{\})?c(?:@\{\})?\}(.*?)\\end\{tabular\}",
                  lambda m: m.group(1).replace("\\\\", " "), body, flags=re.S)  # fmt: skip
    body = re.sub(r"\{@\{\}([^{}]*)@\{\}\}", r"{\1}", body)
    body = re.sub(r">\{[^{}]*\}", "", body)
    body = re.sub(r"S\[[^\]]*\]", "c", body)

    # bibliography -> numbered list (already in citation order)
    b0 = body.index(r"\begin{thebibliography}")
    b1 = body.index(r"\end{thebibliography}") + len(r"\end{thebibliography}")
    items = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem\{|\\end\{thebibliography\})",
                       body[b0:b1], re.S)  # fmt: skip
    refs = (
        "\\section*{References}\n\\begin{enumerate}\n"
        + "".join("\\item " + " ".join(t.split()) + "\n" for _k, t in items)
        + "\\end{enumerate}\n"
    )
    body = body[:b0] + refs + body[b1:]
    body = body.replace("{\\raggedright\\sloppy\n", "").replace("\n}\n\\end", "\n\\end")
    preamble = "\\documentclass{article}\n\\usepackage{amsmath,amssymb}\n\\begin{document}\n"
    return preamble + body + "\n\\end{document}\n", meta


def pandoc_json(latex: str, cwd: Path) -> dict:
    r = subprocess.run(["pandoc", "-f", "latex", "-t", "json"], input=latex, cwd=cwd,
                       capture_output=True, text=True)  # fmt: skip
    if r.returncode != 0:
        raise SystemExit(f"STOP: pandoc failed: {r.stderr[:2000]}")
    for line in r.stderr.splitlines():
        if "Could not convert" in line:
            print(line)
    return json.loads(r.stdout)


def splice_tables(flat: str, cwd: Path) -> dict:
    """Parse every table on its own and put it back in place: in one pass, pandoc's LaTeX
    reader drops some tables when a later table changes how it backtracks."""
    head = flat[: flat.index(r"\begin{document}") + len(r"\begin{document}")]
    tables: list[str] = []

    def hold(m: re.Match) -> str:
        tables.append(m.group(0))
        return f"\n\nTABLEHOLDER{len(tables) - 1}\n\n"

    text = re.sub(r"\\begin\{table\}.*?\\end\{table\}", hold, flat, flags=re.S)
    ast = pandoc_json(text, cwd)
    parsed = []
    for k, t in enumerate(tables):
        blocks = pandoc_json(head + "\n" + t + "\n\\end{document}\n", cwd)["blocks"]
        if not any(b.get("t") in ("Table", "Div") for b in blocks):
            raise SystemExit(f"STOP: table {k + 1} did not parse")
        parsed.append(blocks)

    def walk(blocks: list) -> list:
        out = []
        for b in blocks:
            if b.get("t") == "Para" and len(b["c"]) == 1 and b["c"][0].get("t") == "Str" \
                    and b["c"][0]["c"].startswith("TABLEHOLDER"):  # fmt: skip
                out.extend(parsed[int(b["c"][0]["c"][len("TABLEHOLDER") :])])
                continue
            if b.get("t") == "Div":
                b["c"][1] = walk(b["c"][1])
            out.append(b)
        return out

    ast["blocks"] = walk(ast["blocks"])
    left = json.dumps(ast).count("TABLEHOLDER")
    if left:
        raise SystemExit(f"STOP: {left} table placeholders were not replaced")
    return ast


# ----------------------------------------------------------------------------- styles
def reference_docx(path: Path) -> None:
    """pandoc's default reference.docx with the reference paper's look."""
    from docx import Document
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt, RGBColor

    subprocess.run(["pandoc", "-o", str(path), "--print-default-data-file", "reference.docx"],
                   check=True)  # fmt: skip
    doc = Document(str(path))
    by_name = {s.name.lower(): s for s in doc.styles}

    def font(name: str, face: str, size: float, bold: bool | None = None, colour="000000"):
        style = by_name.get(name.lower())
        if style is None:
            return
        f = style.font
        f.name, f.size, f.color.rgb = face, Pt(size), RGBColor.from_string(colour)
        if bold is not None:
            f.bold = bold
        rpr = style.element.get_or_add_rPr()
        fonts = rpr.find("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}rFonts")
        if fonts is not None:
            for att in ("ascii", "hAnsi", "cs", "eastAsia"):
                fonts.set(f"{{http://schemas.openxmlformats.org/wordprocessingml/2006/main}}{att}",
                          face)  # fmt: skip

    for name in ("Normal", "Body Text", "First Paragraph", "Compact", "Bibliography"):
        font(name, "Times New Roman", 10.5)
    for name in ("Heading 1", "Heading 2", "Heading 3", "Title"):
        font(name, "Arial", {"Heading 1": 13, "Heading 2": 11.5, "Heading 3": 10.5,
                             "Title": 18}[name], True)  # fmt: skip
    for name in ("Abstract", "Author", "Date", "Subtitle"):
        font(name, "Times New Roman", 10.5)
    for name in ("Caption", "Table Caption", "Image Caption"):
        font(name, "Times New Roman", 9.5, False)
        if name.lower() in by_name:
            by_name[name.lower()].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    doc.save(str(path))


def finish(docx: Path, meta: dict) -> None:
    """Three-rule tables, small table text, bold caption labels, keywords and affiliation."""
    from docx import Document
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Pt

    doc = Document(str(docx))
    for table in doc.tables:
        tbl_pr = table._tbl.tblPr
        for old in tbl_pr.findall(qn("w:tblBorders")):
            tbl_pr.remove(old)
        borders = OxmlElement("w:tblBorders")
        for edge, size in (("top", 12), ("bottom", 12), ("left", 0), ("right", 0),
                           ("insideH", 0), ("insideV", 0)):  # fmt: skip
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single" if size else "nil")
            if size:
                el.set(qn("w:sz"), str(size))
                el.set(qn("w:color"), "000000")
            borders.append(el)
        tbl_pr.append(borders)
        if table.rows:
            for cell in table.rows[0].cells:
                tc_pr = cell._tc.get_or_add_tcPr()
                b = OxmlElement("w:tcBorders")
                bottom = OxmlElement("w:bottom")
                bottom.set(qn("w:val"), "single")
                bottom.set(qn("w:sz"), "6")
                b.append(bottom)
                tc_pr.append(b)
        for row in table.rows:
            for cell in row.cells:
                for p in cell.paragraphs:
                    for r in p.runs:
                        r.font.size = Pt(8)
    for p in doc.paragraphs:
        if p.style.name in ("Caption", "Table Caption", "Image Caption") and p.runs:
            m = re.match(r"^((?:Fig\.|Table|Algorithm) \d+\.)", p.text)
            if m and p.runs[0].text.startswith(m.group(1)):
                first = p.runs[0]
                rest = first.text[len(m.group(1)) :]
                first.text = m.group(1)
                first.bold = True
                new = p.add_run(rest)
                first._r.addnext(new._r)
    # affiliation and keywords after the abstract
    for i, p in enumerate(doc.paragraphs):
        if p.style.name == "Abstract":
            last = p
            j = i + 1
            while j < len(doc.paragraphs) and doc.paragraphs[j].style.name == "Abstract":
                last = doc.paragraphs[j]
                j += 1
            kw = doc.add_paragraph()
            r = kw.add_run("Keywords ")
            r.bold = True
            kw.add_run(meta["keywords"].replace(", ", " · "))
            last._p.addnext(kw._p)
            break
    for p in doc.paragraphs:
        if p.style.name == "Author":
            aff = doc.add_paragraph(meta["affiliation"])
            p._p.addnext(aff._p)
            break
    doc.save(str(docx))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--aux", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    aux = checked_path(a.aux, [Path.cwd(), ROOT])
    out = checked_path(a.out, [Path.cwd(), ROOT])
    if out.is_relative_to(ROOT):
        raise SystemExit(
            "STOP: write the Word file outside the repository (Office files are not tracked)"
        )
    labels, cites = read_aux(aux)
    with tempfile.TemporaryDirectory() as tmp:
        media = Path(tmp)
        flat, meta = flatten(TEX.read_text(encoding="utf-8"), labels, cites, media)
        (media / "flat.tex").write_text(flat, encoding="utf-8")
        ref = media / "reference.docx"
        reference_docx(ref)
        abstract = re.sub(r"\s+", " ", meta["abstract"]).strip()
        ast = splice_tables(flat, media)
        (media / "doc.json").write_text(json.dumps(ast), encoding="utf-8")
        cmd = ["pandoc", "doc.json", "-f", "json", "-t", "docx", "--reference-doc", str(ref),
               "-M", f"title={meta['title']}", "-M", f"author={meta['author']}",
               "-M", f"abstract={abstract}", "-o", str(out)]  # fmt: skip
        r = subprocess.run(cmd, cwd=media, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"STOP: pandoc failed: {r.stderr[:2000]}")
        if r.stderr.strip():
            print(r.stderr.strip()[:2000])
    finish(out, meta)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
