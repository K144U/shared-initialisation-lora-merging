#!/usr/bin/env python3
"""Check that a prose rewrite kept every number, citation, cross-reference and
label of the JIIS main text.

    python paper/jiis/intact_check.py <backup dir holding jiis/ and jiis.tex>

Compares the files read by paper/jiis.tex (abstract, sections, declarations)
with the same files in the backup. For each kind of token it prints what
disappeared and what appeared, as multisets, so that a number that moved from
one file to another still counts as kept. Prose changes are expected; any
number listed under "lost" or "new" has to be explained.
"""
from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = ["abstract.tex", "s1_intro.tex", "s2_background.tex", "s3_collapse.tex",
         "s4_theory.tex", "s5_prevalence.tex", "s6_merging.tex", "s7_discussion.tex",
         "s8_conclusion.tex", "declarations.tex"]


def text(root: Path) -> str:
    out = []
    for f in FILES:
        s = (root / f).read_text(encoding="utf-8")
        out.append(re.sub(r"(?m)(?<!\\)%.*$", "", s))
    return "\n".join(out)


def numbers(s: str) -> Counter:
    s = re.sub(r"\\(ref|label|cite[pt]?|eqref|url|includegraphics)(\[[^\]]*\])?\{[^}]*\}", " ", s)
    s = s.replace("{,}", "").replace("\\,", "")
    return Counter(re.findall(r"(?<![A-Za-z_\\])\d+(?:\.\d+)?", s))


def keys(s: str, cmd: str) -> Counter:
    c = Counter()
    for m in re.finditer(r"\\" + cmd + r"(?:\[[^\]]*\])?\{([^}]*)\}", s):
        for k in m.group(1).split(","):
            c[k.strip()] += 1
    return c


def main() -> int:
    old = text(Path(sys.argv[1]) / "jiis")
    new = text(HERE)
    for name, f in [("numbers", numbers),
                    ("citations", lambda s: keys(s, r"cite[pt]?")),
                    ("references", lambda s: keys(s, "ref")),
                    ("labels", lambda s: keys(s, "label"))]:
        a, b = f(old), f(new)
        lost = sorted((a - b).elements())
        gained = sorted((b - a).elements())
        lost_set = sorted(set(a) - set(b))
        new_set = sorted(set(b) - set(a))
        print(f"== {name}: {sum(a.values())} before, {sum(b.values())} after")
        print(f"   values gone entirely: {lost_set}")
        print(f"   values that are new:  {new_set}")
        if name != "numbers":
            print(f"   fewer uses: {lost}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
