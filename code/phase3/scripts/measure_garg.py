#!/usr/bin/env python3
"""Geometry of notes/prereg_garg_2026-12-11.md (CPU).

Part F: Algorithm 1's median principal cosine of the 8 fixed cohorts
(<base> x {seed1fx, indep1fx}). Part Q: median principal cosine and kappa(Hbar)
(median over the 8 sampled layers) of the 7 Qwen cohorts and Qwen indep1. The
functions are measure_regimes.py's, which the Llama ablation used.

  RDMERGE_ROOT=~/projects/rdmerge_v3 python measure_garg.py
      -> results/phase3/garg_geometry.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_regimes import measure, median_cosine  # noqa: E402
from _c1019 import RES, ROOT  # noqa: E402

TASK_DIRS = ["gsm8k", "alpaca", "magicoder", "flores"]
BASES = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
QCOHORTS = ["s_sast", "s_sait", "s_iast", "k_lr3", "k_amult4", "ki_lr3", "ki_amult4"]


def dirs(root: Path, cohort: str) -> list[Path]:
    d = [root / t / cohort for t in TASK_DIRS]
    missing = [x for x in d if not (x / "adapter_model.safetensors").exists()]
    if missing:
        raise SystemExit(f"REFUSING: missing {missing[0]}")
    return d


def main() -> int:
    out = {"rules": "notes/prereg_garg_2026-12-11.md", "F": {}, "Q": {}}
    for b in BASES:
        for c in ("seed1fx", "indep1fx"):
            out["F"][f"{b}|{c}"] = {"median_cos": median_cosine(dirs(ROOT / "artifacts" / "lora" / b, c))}
            print("F", b, c, out["F"][f"{b}|{c}"], flush=True)
    reg = ROOT / "artifacts" / "lora_regimes" / "qwen25_7b"
    for c in QCOHORTS + ["indep1"]:
        root = ROOT / "artifacts" / "lora" / "qwen25_7b" if c == "indep1" else reg
        out["Q"][c] = measure(dirs(root, c))
        print("Q", c, out["Q"][c], flush=True)
    (RES / "garg_geometry.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
