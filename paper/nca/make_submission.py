#!/usr/bin/env python3
"""Build the NCA upload folder: ../../../nca_upload (outside the repository).

NCA reviews double-blind and wants editable source files with every
submission. This script writes:

  01_manuscript.pdf          the anonymised main paper, compiled from the flat source
  02_latex_source.zip        nca.tex and its section files in one folder, the
                             sn-jnl class, sn-basic.bst, nca.bbl, a references.bib
                             holding only the cited entries, and the figures
  03_title_page.pdf          names, affiliations, declarations (not for reviewers)
  04_cover_letter.pdf        the cover letter
  ESM_1.pdf                  Online Resource 1, the supplement

Editorial Manager unpacks every archive it is given (.zip, .tar.gz, .rar), so
the anonymised code archive (../../../nca_esm2/ESM_2.zip, from build_esm2.py)
is not uploaded. The paper says it is available to reviewers through the
editor on request. The LaTeX zip is meant to be unpacked.
  abstract.txt, cover_letter.txt   plain text for the submission form

In the flat source, \\input{nca/x} becomes \\input{x}, figure paths lose their
folders, every \\ref{S-...} into the supplement becomes the number it resolves to
(read from nca_supplement.aux), and the text of every comment is removed (the
% sign stays, so spacing does not change). Figures and both PDFs lose their
creation dates, which carry the authors' time zone. The flat copy is compiled
and must give the same page count and text as paper/nca.pdf. Everything that
reviewers see (01, 02, ESM_1) is scanned for identifying terms, and nothing is
written if one is found.

    bash paper/nca/build.sh && python -I paper/nca/make_submission.py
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

import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
OUT = PAPER.parent.parent / "nca_upload"
ESM2 = PAPER.parent.parent / "nca_esm2" / "ESM_2.zip"
TEX_BIN = Path("D:/texlive/2026/bin/windows")

LEAK = re.compile(
    r"pathak|sankalp|k144u|sanjay|jiit|jaypee|juet|piyush|95154157|231b220|ramanujan|edusphere|"
    r"shared-initialisation-lora-merging|initialisation-sets-the-conditioning|/home/sanjay|\+0530|\+05:30|"
    r"05'30'|05'1800'|0009-0006-5666|0000-0002-2279|0009-0000-8033|(?<![a-z])garg(?!oyle|iulo)|"
    r"madhya|guna,|172\.16\.|github\.com/k144u|\bsingh\b", re.I)


def tex_env() -> dict:
    env = dict(os.environ)
    if TEX_BIN.exists():
        env["PATH"] = str(TEX_BIN) + os.pathsep + env.get("PATH", "")
    env["SOURCE_DATE_EPOCH"] = "1797811200"  # 2026-12-21 00:00 UTC, no local time zone
    env["FORCE_SOURCE_DATE"] = "1"
    return env


def run(cmd: list[str], cwd: Path) -> None:
    exe = shutil.which(cmd[0], path=tex_env()["PATH"]) or cmd[0]
    r = subprocess.run([exe] + cmd[1:], cwd=cwd, capture_output=True, env=tex_env())
    if r.returncode:
        sys.exit(f"{cmd[0]} failed in {cwd}; see its log")


def supplement_labels() -> dict[str, str]:
    aux = (PAPER / "nca_supplement.aux").read_text(encoding="utf-8", errors="replace")
    return {m.group(1): m.group(2)
            for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{([^{}]*)\}", aux)}


def flat_name(path: str) -> str:
    """Figure name in the flat source, without the earlier venue's suffix."""
    return Path(path).name.replace("_jiis", "")


def flatten(text: str, labels: dict[str, str], figures: set[str]) -> str:
    text = re.sub(r"\\input\{nca/([^}]*)\}", r"\\input{\1}", text)

    def fig(m):
        figures.add(m.group(2))
        return m.group(1) + flat_name(m.group(2)) + "}"
    text = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?\{)([^}]*)\}", fig, text)

    def ref(m):
        if m.group(1) not in labels:
            sys.exit(f"supplement label {m.group(1)} not in nca_supplement.aux; build first")
        return labels[m.group(1)]
    text = re.sub(r"\\ref\{S-([^}]*)\}", ref, text)
    text = re.sub(r"\\usepackage\{xr-hyper\}\n", "", text)
    text = re.sub(r"\\externaldocument\[S-\]\{nca_supplement\}\n", "", text)
    # keep each % (it can suppress a space) but drop the comment's text
    return re.sub(r"(?m)(?<!\\)%.*$", "%", text)


def cited_bib() -> str:
    aux = (PAPER / "nca.aux").read_text(encoding="utf-8", errors="replace")
    keys = set()
    for m in re.finditer(r"\\citation\{([^}]*)\}", aux):
        keys.update(k.strip() for k in m.group(1).split(","))
    bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    entries = re.split(r"(?m)^(?=@)", bib)
    keep = [e for e in entries
            if (m := re.match(r"@\w+\{([^,\s]+),", e)) and m.group(1) in keys]
    found = {re.match(r"@\w+\{([^,\s]+),", e).group(1) for e in keep}
    if keys - found:
        sys.exit(f"cited keys missing from references.bib: {sorted(keys - found)}")
    return "".join(e.rstrip() + "\n\n" for e in keep)


def strip_dates(src: Path, dst: Path) -> None:
    doc = fitz.open(src)
    meta = {k: v for k, v in doc.metadata.items() if k not in ("format", "encryption")}
    meta.update(creationDate="", modDate="", author="")
    doc.set_metadata(meta)
    doc.del_xml_metadata()
    # included figures keep their own info dictionaries (/PTEX.InfoDict)
    for x in range(1, doc.xref_length()):
        for key in ("CreationDate", "ModDate"):
            if doc.xref_get_key(x, key)[0] != "null":
                doc.xref_set_key(x, key, "null")
    doc.save(dst, garbage=3, deflate=True)


def pdf_strings(pdf: Path) -> str:
    doc = fitz.open(pdf)
    parts = [str(doc.metadata)]
    parts += [p.get_text() for p in doc]
    parts += [doc.xref_object(x, compressed=False) for x in range(1, doc.xref_length())]
    # font subset tags (e.g. ABCDEF+CMR10) are random letters, not text
    return re.sub(r"\b[A-Z]{6}\+", "+", "\n".join(parts))


def pdftext(pdf: Path) -> str:
    return re.sub(r"\s+", " ", "".join(p.get_text() for p in fitz.open(pdf)))


def scan(name: str, s: str, bad: list) -> None:
    for m in LEAK.finditer(s):
        bad.append((name, s[max(0, m.start() - 40):m.end() + 40]))


def to_targz(zpath: Path, out: Path) -> None:
    import io
    import tarfile
    with zipfile.ZipFile(zpath) as z, tarfile.open(out, "w:gz") as t:
        for i in z.infolist():
            if i.is_dir():
                continue
            data = z.read(i)
            ti = tarfile.TarInfo(i.filename)
            ti.size = len(data)
            ti.mtime = 1797811200
            ti.mode = 0o644
            t.addfile(ti, io.BytesIO(data))


def main() -> int:
    for need in ("nca.pdf", "nca_supplement.pdf", "nca.bbl", "nca.aux", "nca_supplement.aux",
                 "nca_titlepage.pdf", "nca_cover_letter.pdf"):
        if not (PAPER / need).exists():
            sys.exit(f"missing paper/{need}: run bash paper/nca/build.sh and build the title page and letter")
    labels = supplement_labels()
    figures: set[str] = set()

    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "src"
        src.mkdir()
        root = flatten((PAPER / "nca.tex").read_text(encoding="utf-8"), labels, figures)
        (src / "nca.tex").write_text(root, encoding="utf-8", newline="\n")
        queue, done = re.findall(r"\\input\{([^}]*)\}", root), set()
        while queue:
            name = queue.pop(0)
            if name in done:
                continue
            done.add(name)
            raw = (HERE / f"{name}.tex").read_text(encoding="utf-8")
            queue += re.findall(r"\\input\{nca/([^}]*)\}", raw)
            (src / f"{name}.tex").write_text(flatten(raw, labels, figures), encoding="utf-8",
                                             newline="\n")
        for name in ("sn-jnl.cls", "sn-basic.bst"):
            shutil.copy(HERE / name, src / name)
        shutil.copy(PAPER / "nca.bbl", src / "nca.bbl")
        (src / "references.bib").write_text(cited_bib(), encoding="utf-8", newline="\n")
        for f in sorted(figures):
            strip_dates(PAPER / f, src / flat_name(f))
        left = [p.name for p in src.glob("*.tex")
                if re.search(r"\\ref\{S-|nca/|nc/figures/", p.read_text(encoding="utf-8"))]
        if left:
            sys.exit(f"unflattened paths left in {left}")

        # compile a copy of the flat source (bibtex included) and compare with nca.pdf
        build = Path(tmp) / "build"
        shutil.copytree(src, build)
        (build / "nca.bbl").unlink()
        run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "nca.tex"], build)
        run(["bibtex", "nca"], build)
        for _ in range(2):
            run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "nca.tex"], build)
        log = (build / "nca.log").read_text(encoding="utf-8", errors="replace")
        pages = re.search(r"Output written on .*?\((\d+) pages", log).group(1)
        undefined = len(re.findall(r"undefined", log))
        same = pdftext(build / "nca.pdf") == pdftext(PAPER / "nca.pdf")
        print(f"flat source: {pages} pages, {undefined} undefined, same text as nca.pdf: {same}")
        if undefined or not same:
            sys.exit("the flat source does not reproduce paper/nca.pdf")

        stage = Path(tmp) / "out"
        stage.mkdir()
        strip_dates(build / "nca.pdf", stage / "01_manuscript.pdf")
        with zipfile.ZipFile(stage / "02_latex_source.zip", "w", zipfile.ZIP_DEFLATED) as z:
            for p in sorted(src.iterdir()):
                z.write(p, p.name)
        strip_dates(PAPER / "nca_supplement.pdf", stage / "ESM_1.pdf")

        # scan everything reviewers see
        bad: list = []
        for p in sorted(src.iterdir()):
            if p.suffix == ".pdf":
                scan(f"02/{p.name}", pdf_strings(p), bad)
            else:
                scan(f"02/{p.name}", p.read_text(encoding="utf-8", errors="replace"), bad)
        for n in ("01_manuscript.pdf", "ESM_1.pdf"):
            scan(n, pdf_strings(stage / n), bad)
        if bad:
            for n, ctx in bad[:40]:
                print("LEAK", n, ascii(ctx))
            sys.exit(f"{len(bad)} leaks; nothing written")

        if OUT.exists():
            shutil.rmtree(OUT)
        shutil.copytree(stage, OUT)
    shutil.copy(PAPER / "nca_titlepage.pdf", OUT / "03_title_page.pdf")
    shutil.copy(PAPER / "nca_cover_letter.pdf", OUT / "04_cover_letter.pdf")

    abstract = re.sub(r"(?m)^%.*\n", "", (HERE / "abstract.tex").read_text(encoding="utf-8"))
    abstract = " ".join(abstract.split())
    (OUT / "abstract.txt").write_text(abstract + "\n", encoding="utf-8")
    letter = (HERE / "cover_letter.md").read_text(encoding="utf-8")
    body = letter.split("\n---\n")[1].strip()
    (OUT / "cover_letter.txt").write_text(body + "\n", encoding="utf-8")
    print(f"abstract: {len(abstract.split())} words; scan clean")
    for p in sorted(OUT.iterdir()):
        print(f"  {p.name}  ({p.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
