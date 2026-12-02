#!/usr/bin/env python3
"""Manifests of notes/prereg_twosided_2026-12-02.md: the gate (references of the
four seed1 units) and the 24 units. Cohort index is the outer loop, so shared
and independent cohorts of one index run next to each other."""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(os.environ.get("RDMERGE_ROOT", Path(__file__).resolve().parents[3]))
CFG = ROOT / "code" / "phase3" / "configs"
BASES = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
CMD = "python code/phase3/eval/run_cohort_cell.py --base {b} --cohort {c}"
RES = "results/phase3/twosided/{b}__{c}"


def main():
    for b in BASES:
        for t in ("gsm8k", "alpaca", "magicoder", "flores"):
            for c in [f"{a}{k}" for a in ("seed", "indep") for k in (1, 2, 3)]:
                p = ROOT / "artifacts" / "lora" / b / t / c / "adapter_model.safetensors"
                if not p.exists():
                    raise SystemExit(f"missing {p}")
    gate = [{"name": f"gate__{b}", "cmd": CMD.format(b=b, c="seed1") + " --only refs",
             "done": RES.format(b=b, c="seed1") + "/refs.json", "min_free_gb": 32.0} for b in BASES]
    units = [{"name": f"twosided__{b}__{a}{k}", "cmd": CMD.format(b=b, c=f"{a}{k}"),
              "done": RES.format(b=b, c=f"{a}{k}") + "/_DONE", "min_free_gb": 32.0}
             for k in (1, 2, 3) for b in BASES for a in ("seed", "indep")]
    assert len(units) == 24
    (CFG / "twosided_gate_manifest.json").write_text(json.dumps(gate, indent=1))
    (CFG / "twosided_manifest.json").write_text(json.dumps(units, indent=1))
    print("wrote gate (4) and units (24)")


if __name__ == "__main__":
    main()
