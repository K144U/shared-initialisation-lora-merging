#!/usr/bin/env python3
"""Build Online Resource 2 (ESM_2.zip) for the double-blind NCA submission.

    python -I paper/nca/build_esm2.py

Source: the tree (not the history) of the latest local public build,
../rdmerge-public.git at TIP. The steps:
1. drop the per-example generation logs (*.jsonl), the manuscripts (paper/),
   README, CITATION.cff and the two publishing scripts;
2. rename paths that carry a person's name;
3. replace names of people, accounts, machines and addresses in every text file;
4. add the NCA analysis scripts and an anonymous README;
5. rescan every file and refuse to write the zip if anything identifying is
   left.

This script lists the names it removes, so it is never copied into the archive.
"""
from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent              # paper/nca
REPO = HERE.parents[1]                              # rdmerge
PUBLIC = REPO.parent / "rdmerge-public.git"
TIP = "f78a4e0"
OUT = REPO.parent / "nca_esm2"                       # short path: Windows' 260-character limit
TREE = OUT / "tree"
ZIP = OUT / "ESM_2.zip"

DROP_TOP = ["paper", "README.md", "CITATION.cff", ".gitignore"]
DROP_FILES = ["code/phase3/scripts/build_public_repo.sh", "code/phase3/scripts/build_anon_bundle.sh"]
# Notes the supplement cites that the public tip dropped: their committed versions.
EXTRA_NOTES = ["check_solve_precision_2026-10-24.md", "check_solve_precision_result_2026-10-24.md",
               "rerun_lost_cells_2026-10-26.md", "rescale_results_2026-12-16.md",
               "twosided_results_2026-12-06.md"]
NCA_SCRIPTS = ["verify_claims.py", "make_rescale_figure.py", "make_rescale_table.py",
               "make_supp_tables.py", "make_jiis_figures.py"]

# Text rules, applied in order (case-insensitive unless noted).
RULES = [
    (r"Prof\. Garg's handwritten review", "An internal handwritten review"),
    (r"/home/sanjay\.g", "/home/anon"),
    (r"sanjay\.g@[0-9.]+", "anon@cluster"),
    (r"sanjay\.g", "anon"),
    (r"sanjay_orig", "anon_orig"),
    (r"jiit[-_]?gpu0?1", "gpu-node-01"),
    (r"jiit[-_]?master", "cluster-head"),
    (r"jiit_?231b220", "account-2"),
    (r"jiit", "cluster"),
    (r"172\.16\.176", "10.0.0"),
    (r"Copyright \(c\) 2026 Sankalp Pathak, Sanjay Garg and Piyush Kumar Singh",
     "Copyright (c) 2026 The authors (names withheld for double-blind review)"),
]
GARG = re.compile(r"(?<![a-z])garg(?!oyle|iulo)", re.I)


def garg_sub(s: str) -> str:
    return GARG.sub(lambda m: "FOLLOWUP" if m.group(0).isupper() else
                    ("Followup" if m.group(0)[0].isupper() else "followup"), s)


LEAK = re.compile(
    r"pathak|sankalp|k144u|sanjay|jiit|jaypee|juet|piyush|95154157|231b220|ramanujan|edusphere|"
    r"shared-initialisation-lora-merging|initialisation-sets-the-conditioning|/home/sanjay|\+0530|\+05:30|"
    r"0009-0006-5666|0000-0002-2279|0009-0000-8033|(?<![a-z])garg(?!oyle|iulo)|madhya|172\.16\.|"
    r"pathaksankalp|piyushsingh|github\.com/k144u", re.I)
# Words that contain a leak term by chance, in generated text of the evaluation sets.
SINGH_OK = re.compile(r"tsinghua|housinghunt", re.I)

README = """# Online Resource 2: code, configurations and results (anonymised review copy)

This archive accompanies the manuscript "Shared Initialisation Silently Breaks
Adapter-Only LoRA Solvers, and a One-Minute Audit That Detects It", submitted to
Neural Computing and Applications for double-blind review.

It is a snapshot of the authors' repository without its version history. In
this review copy, names of people, accounts and machines are replaced by
placeholders (for example `/home/anon`, `gpu-node-01`, `followup`), and files
named after a person are renamed. Otherwise every file is as committed. The
public repository, with the full commit history that Table S1 of Online
Resource 1 cites, will be linked in the published article.

Per-example records are left out for size: the generation logs (`*.jsonl`)
and, inside the per-cell result files, every list of 100 or more per-example
records (such files carry `per_example_records_omitted` with the count). The
per-cell scores and the summaries the manuscript reads are kept. The full
records are available on request through the editor and will be in the
public repository.

## Layout

- `code/phase3/`: training, merging, evaluation and analysis code
  (`merging/` the merge methods, `eval/` the NLL and accuracy harnesses,
  `scripts/` generators, analyzers and launchers, `configs/` every cell's
  configuration, including its seeds).
- `code/phase3/scripts/audit_cohort.py`: the audit of Algorithm 1. It reads
  only the A factors of PEFT adapter files.
- `notes/prereg_*.md`: the registrations (Online Resource 1, Appendix B).
- `results/phase3/`: per-cell results (JSON) and the summaries from which the
  manuscript's numbers are read.
- `paper/nca/verify_claims.py`: re-reads the summaries and checks each number
  the manuscript states (`python paper/nca/verify_claims.py`).

## Requirements

Python 3 and the packages in `requirements.txt`. The audit needs only PyTorch
and safetensors and runs on a CPU.
"""


def main() -> int:
    if OUT.exists():
        shutil.rmtree(OUT)
    TREE.mkdir(parents=True)
    tar = subprocess.run(["git", "-C", str(PUBLIC), "archive", "--format=tar", TIP],
                         check=True, capture_output=True).stdout
    with tarfile.open(fileobj=io.BytesIO(tar)) as t:
        t.extractall(TREE, filter="data")
    for p in list(TREE.rglob("*.jsonl*")):
        p.unlink()
    for d in DROP_TOP:
        q = TREE / d
        shutil.rmtree(q) if q.is_dir() else q.unlink()
    for f in DROP_FILES:
        (TREE / f).unlink()

    # 1b. per-example records inside per-cell results (lists of 100 or more
    # records) are emptied for size; the summaries in results/phase3/*.json,
    # from which the manuscript's numbers are read, are kept whole
    slim = 0
    for p in (TREE / "results").rglob("*.json"):
        if p.parent == TREE / "results" / "phase3":
            continue
        try:
            o = json.loads(p.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        dropped = 0

        def walk(x):
            nonlocal dropped
            if isinstance(x, dict):
                for k, v in x.items():
                    if isinstance(v, list) and len(v) >= 100 and all(isinstance(e, dict) for e in v):
                        dropped += len(v)
                        x[k] = []
                    else:
                        walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
        walk(o)
        if dropped and isinstance(o, dict):
            o["per_example_records_omitted"] = dropped
            p.write_text(json.dumps(o, indent=1), encoding="utf-8")
            slim += 1
    print(f"per-cell result files slimmed: {slim}")

    for f in EXTRA_NOTES:
        blob = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:notes/{f}"],
                              check=True, capture_output=True).stdout
        (TREE / "notes" / f).write_bytes(blob)

    # 2. rename paths with a name in them, deepest first
    for p in sorted(TREE.rglob("*"), key=lambda x: -len(x.parts)):
        if GARG.search(p.name):
            p.rename(p.with_name(garg_sub(p.name)))

    # 3. text rules
    changed = 0
    for p in TREE.rglob("*"):
        if not p.is_file():
            continue
        b = p.read_bytes()
        try:
            s = b.decode("utf-8")
        except UnicodeDecodeError:
            continue                    # binary; scanned below as bytes
        t = s
        for pat, rep in RULES:
            t = re.sub(pat, rep, t, flags=re.I)
        t = garg_sub(t)
        if t != s:
            p.write_bytes(t.encode("utf-8"))
            changed += 1

    # 4. the NCA scripts and the README
    (TREE / "paper" / "nca").mkdir(parents=True)
    for f in NCA_SCRIPTS:
        s = garg_sub((HERE / f).read_text(encoding="utf-8"))
        (TREE / "paper" / "nca" / f).write_text(s, encoding="utf-8")
    (TREE / "README.md").write_text(README, encoding="utf-8")

    # 5. rescan everything, names and contents, failing loudly
    bad = []
    for p in sorted(TREE.rglob("*")):
        rel = p.relative_to(TREE).as_posix()
        if LEAK.search(rel):
            bad.append(("name", rel, rel))
        if not p.is_file():
            continue
        s = p.read_bytes().decode("utf-8", errors="replace")
        for m in LEAK.finditer(s):
            bad.append(("text", rel, s[max(0, m.start() - 40):m.end() + 40]))
        for m in re.finditer(r"\bsingh\b", s, re.I):
            ctx = s[max(0, m.start() - 20):m.end() + 20]
            if not SINGH_OK.search(ctx):
                bad.append(("text", rel, ctx))
    print(f"files rewritten: {changed}")
    if bad:
        for k, rel, ctx in bad[:40]:
            print("LEAK", k, rel, ascii(ctx))
        print(f"{len(bad)} leaks; no zip written")
        return 1

    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for p in sorted(TREE.rglob("*")):
            if p.is_file():
                z.write(p, "ESM_2/" + p.relative_to(TREE).as_posix())
    n = sum(1 for p in TREE.rglob("*") if p.is_file())
    print(f"{ZIP}: {n} files, {ZIP.stat().st_size / 2**20:.0f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
