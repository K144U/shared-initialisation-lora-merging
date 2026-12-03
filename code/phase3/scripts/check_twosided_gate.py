#!/usr/bin/env python3
"""Gate of notes/prereg_twosided_2026-12-02.md: base and own-adapter NLLs of the
four seed1 units against published values, tolerance 0.01 nats, one marker
logs/GATE_PASSED_<base> per base that passes. Exit 0 only if all four do.
twosided_gate_reference.json names the published cell each value comes from; see
the note's deviation of 2026-12-03 for why they are the plain-loader cells."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
REF = HERE.parent / "twosided_gate_reference.json"
TOL = 0.01


def mean(rows):
    return sum(r["nll_sum"] for r in rows) / sum(r["n"] for r in rows)


def main() -> int:
    ref, ok = json.loads(REF.read_text()), True
    for b, want in ref.items():
        p = ROOT / "results/phase3/twosided" / f"{b}__seed1" / "refs.json"
        if not p.exists():
            print(b, "MISSING"); ok = False
            (ROOT / "logs" / f"GATE_PASSED_{b}").unlink(missing_ok=True)
            continue
        d = json.loads(p.read_text())
        worst = 0.0
        for t in want["base"]:
            for kind, rows in (("base", d["base_nll"][t]), ("own", d["own_nll"][t])):
                got = mean(rows); diff = got - want[kind][t]; worst = max(worst, abs(diff))
                if abs(diff) > TOL:
                    print(f"  {b} {kind} {t}: got {got:.4f} published {want[kind][t]:.4f}")
        ok &= worst <= TOL
        marker = ROOT / "logs" / f"GATE_PASSED_{b}"
        if worst <= TOL:
            marker.write_text(f"max |d| {worst:.4f} nats against {want['source']}")
        elif marker.exists():
            marker.unlink()
        print(b, "PASS" if worst <= TOL else "FAIL", f"max |d| = {worst:.4f}",
              "| GSM8K base {accuracy:.3f} cut {cut_rate:.3f}".format(**d["acc"]["base"]["gsm8k"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
