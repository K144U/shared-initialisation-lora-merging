#!/usr/bin/env python3
"""Manifests of notes/prereg_rescale_2026-12-15.md: one smoke unit (tiny data,
its own output directory, never read by the analyzer) and the 24 units of the
second evaluation. Cohort index is the outer loop, as in gen_twosided.py, so
shared and independent cohorts of one index run next to each other.

Run 2 (Deviations, 2026-12-16): cells are named rescale2__* so their logs and
claims do not mix with the first run's, and the generator refuses to write
anything until the first run's outputs have moved to rescale_run1 and
rescale_smoke_run1."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("RDMERGE_ROOT", Path(__file__).resolve().parents[3]))
CFG = ROOT / "code" / "phase3" / "configs"
BASES = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
CMD = "python code/phase3/eval/run_rescale_cell.py --base {b} --cohort {c}"
RES = "results/phase3/{d}/{b}__{c}"
RUN = "rescale2"


def main():
    for b in BASES:
        for c in [f"{a}{k}" for a in ("seed", "indep") for k in (1, 2, 3)]:
            src = ROOT / RES.format(d="twosided", b=b, c=c)
            for f in ("_DONE", "refs.json", "wudi_pub.json", "wudi_cf.json",
                      "regmean_1e-6.json", "fw_dare_ties.json", "mean.json"):
                if not (src / f).exists():
                    raise SystemExit(f"missing {src / f}")
    for d in ("rescale", "rescale_smoke"):
        if (ROOT / "results/phase3" / d).exists() and not (ROOT / "results/phase3" / f"{d}_run1").exists():
            raise SystemExit(f"results/phase3/{d} holds the first run: move it to {d}_run1 first")
    smoke = [{"name": f"{RUN}_smoke__llama31_8b__seed1",
              "cmd": CMD.format(b="llama31_8b", c="seed1") + " --smoke",
              "done": RES.format(d="rescale_smoke", b="llama31_8b", c="seed1") + "/_DONE",
              "min_free_gb": 32.0}]
    units = [{"name": f"{RUN}__{b}__{a}{k}", "cmd": CMD.format(b=b, c=f"{a}{k}"),
              "done": RES.format(d="rescale", b=b, c=f"{a}{k}") + "/_DONE", "min_free_gb": 32.0}
             for k in (1, 2, 3) for b in BASES for a in ("seed", "indep")]
    assert len(units) == 24
    (CFG / f"{RUN}_smoke_manifest.json").write_text(json.dumps(smoke, indent=1))
    (CFG / f"{RUN}_manifest.json").write_text(json.dumps(units, indent=1))
    print(f"wrote {RUN} smoke (1) and units (24)")


if __name__ == "__main__":
    main()
