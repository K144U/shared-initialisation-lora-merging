#!/usr/bin/env python3
"""Per-cohort numbers of the two-sided experiment, for the paper's tables and
figures. Uses analyze_twosided.load, so it refuses partial reads in the same
way and selects scales the same way. Written 2026-12-07, after the registered
analysis; it computes nothing that analysis did not, it only keeps the cohorts
apart instead of averaging them.

    python code/phase3/scripts/export_twosided_percohort.py
writes results/phase3/twosided_percohort.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_twosided as az  # noqa: E402


def main() -> int:
    overlap = json.loads((az.ROOT / "data" / "twosided_eval.json").read_text())["overlap"]
    rows, refs = az.load(az.RES, overlap)
    out = {"rows": {}, "refs": {f"{b}|{c}": v for (b, c), v in refs.items()}}
    for (b, c, r), x in rows.items():
        out["rows"][f"{b}|{c}|{r}"] = {
            "selected": x["selected"],
            "worst_by_scale": {str(k): v for k, v in x["worst"].items()},
            "acc_by_scale": {str(k): v for k, v in x["acc"].items()},
        }
    p = az.ROOT / "results" / "phase3" / "twosided_percohort.json"
    p.write_text(json.dumps(out, indent=1))
    print("wrote", p, len(out["rows"]), "rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
