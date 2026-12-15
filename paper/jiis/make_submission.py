#!/usr/bin/env python3
"""Build the JIIS upload package in paper/jiis/submission/ (gitignored).

JIIS takes LaTeX source without subfolders. This script writes:

  01_manuscript.pdf              the main paper as built by build.sh
  ESM_1.pdf                       Online Resource 1, the supplement (JIIS: name ESM files "ESM_1.pdf", ...)
  03_latex_source_flat.zip       every file in one folder: jiis.tex, the section
                                 files, the class, the style, the .bbl and the figures
  abstract.txt, cover_letter.txt plain text for the submission form

In the flat source, \\input{jiis/x} becomes \\input{x}, figure paths lose their
folders, and every reference into the supplement (\\ref{S-...}) is replaced by
the number it resolves to, read from jiis_supplement.aux, so the source needs
neither xr-hyper nor the supplement to compile. The script then compiles the
flat copy in a temporary folder and checks that it gives the same page count
and the same text as paper/jiis.pdf.

    bash paper/jiis/build.sh && python paper/jiis/make_submission.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
OUT = HERE / "submission"
TEX_BIN = Path("D:/texlive/2026/bin/windows")


def tex_env() -> dict:
    env = dict(os.environ)
    if TEX_BIN.exists():
        env["PATH"] = str(TEX_BIN) + os.pathsep + env.get("PATH", "")
    return env


def supplement_labels() -> dict[str, str]:
    aux = (PAPER / "jiis_supplement.aux").read_text(encoding="utf-8", errors="replace")
    labels = {}
    for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^{}]*)\}", aux):
        labels[m.group(1)] = m.group(2)
    return labels


def flatten(text: str, labels: dict[str, str], figures: set[str]) -> str:
    text = re.sub(r"\\input\{jiis/([^}]*)\}", r"\\input{\1}", text)
    text = text.replace("\\bibliographystyle{jiis/spbasic}", "\\bibliographystyle{spbasic}")

    def fig(m):
        figures.add(m.group(2))
        return m.group(1) + Path(m.group(2)).name + "}"
    text = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?\{)([^}]*)\}", fig, text)

    def ref(m):
        key = m.group(1)
        if key not in labels:
            sys.exit(f"supplement label {key} not in jiis_supplement.aux; build first")
        return labels[key]
    text = re.sub(r"\\ref\{S-([^}]*)\}", ref, text)
    # xr-hyper is no longer needed
    text = re.sub(r"\\usepackage\{xr-hyper\}\n", "", text)
    text = re.sub(r"% Labels of the supplementary material[^\n]*\n", "", text)
    text = re.sub(r"\\externaldocument\[S-\]\{jiis_supplement\}\n", "", text)
    return text


def pdftext(pdf: Path) -> str:
    r = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True,
                       text=True, encoding="utf-8", errors="replace")
    return re.sub(r"\s+", " ", r.stdout)


def main() -> int:
    for need in ("jiis.pdf", "jiis_supplement.pdf", "jiis.bbl", "jiis_supplement.aux"):
        if not (PAPER / need).exists():
            sys.exit(f"missing paper/{need}: run bash paper/jiis/build.sh first")
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir()
    labels = supplement_labels()
    figures: set[str] = set()

    src = OUT / "src"
    src.mkdir()
    root = flatten((PAPER / "jiis.tex").read_text(encoding="utf-8"), labels, figures)
    inputs = re.findall(r"\\input\{([^}]*)\}", root)
    (src / "jiis.tex").write_text(root, encoding="utf-8", newline="\n")
    queue, done = list(inputs), set()
    while queue:  # section files may \input generated tables (tab_seeds_qwen)
        name = queue.pop(0)
        if name in done:
            continue
        done.add(name)
        raw = (HERE / f"{name}.tex").read_text(encoding="utf-8")
        queue += re.findall(r"\\input\{jiis/([^}]*)\}", raw)
        t = flatten(raw, labels, figures)
        (src / f"{name}.tex").write_text(t, encoding="utf-8", newline="\n")
    for name in ("svjour3.cls", "svglov3.clo", "spbasic.bst"):
        shutil.copy(HERE / name, src / name)
    shutil.copy(PAPER / "jiis.bbl", src / "jiis.bbl")
    for f in sorted(figures):
        shutil.copy(PAPER / f, src / Path(f).name)
    def code(p: Path) -> str:  # the file without its comments
        return re.sub(r"(?m)(?<!\\)%.*$", "", p.read_text(encoding="utf-8"))
    left = [p for p in src.iterdir() if p.suffix == ".tex"
            and re.search(r"\\ref\{S-|jiis/|nc/figures/", code(p))]
    if left:
        sys.exit(f"unflattened paths left in {[p.name for p in left]}")

    # compile the flat copy and compare with the built PDF
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for p in src.iterdir():
            shutil.copy(p, t / p.name)
        for _ in range(3):
            exe = shutil.which("pdflatex", path=tex_env()["PATH"]) or "pdflatex"
            r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error",
                                "jiis.tex"], cwd=t, capture_output=True, env=tex_env())
            if r.returncode:
                sys.exit("flat source does not compile; see " + str(t / "jiis.log"))
        log = (t / "jiis.log").read_text(encoding="utf-8", errors="replace")
        pages = re.search(r"Output written on .*?\((\d+) pages", log).group(1)
        undefined = len(re.findall(r"undefined", log))
        same = pdftext(t / "jiis.pdf") == pdftext(PAPER / "jiis.pdf")
    print(f"flat source: {pages} pages, {undefined} undefined, same text as jiis.pdf: {same}")
    if undefined or not same:
        sys.exit("the flat source does not reproduce paper/jiis.pdf")

    with zipfile.ZipFile(OUT / "03_latex_source_flat.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(src.iterdir()):
            z.write(p, p.name)
    shutil.rmtree(src)
    shutil.copy(PAPER / "jiis.pdf", OUT / "01_manuscript.pdf")
    shutil.copy(PAPER / "jiis_supplement.pdf", OUT / "ESM_1.pdf")

    abstract = re.sub(r"(?m)^%.*\n", "", (HERE / "abstract.tex").read_text(encoding="utf-8"))
    abstract = " ".join(abstract.split())
    (OUT / "abstract.txt").write_text(abstract + "\n", encoding="utf-8")
    letter = (HERE / "cover_letter.md").read_text(encoding="utf-8")
    body = letter.split("\n---\n", 1)[1].strip()
    (OUT / "cover_letter.txt").write_text(body + "\n", encoding="utf-8")
    print(f"abstract: {len(abstract.split())} words")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name}  ({p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
