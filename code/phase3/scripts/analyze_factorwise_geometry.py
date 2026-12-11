#!/usr/bin/env python3
"""What PEFT's factor-wise merges do to the update, per kind of cohort (CPU).

Added after the second evaluation, to look for a reason why PEFT `dare_ties` at
weight 1 fails on shared cohorts (co-author's point 4). Not registered:
descriptive only.

For each base and cohort, on the 8 sampled modules of drift_theory.layer_keys,
the factors of the four adapters go through the installed PEFT's own merge
functions exactly as `add_weighted_adapter` calls them (weight 1, scaling
s = alpha / r on both factors as sqrt(w s), density 0.2, sign method "total").
The merged update is B_m A_m (the merged adapter's own scaling is c = 1). It is
compared with the mean update M = (1/T) sum_t s B_t A_t:

  ratio      ||B_m A_m|| / ||M||
  cos        cosine between B_m A_m and M (flattened)
  a_ratio    ||A_m|| / mean_t ||A_t||

Medians over the sampled modules. DARE draws its masks from torch's RNG, seeded
once per (cohort, rule) with 20260518, so the masks differ from the evaluation's
but follow the same law.

  RDMERGE_ROOT=~/projects/rdmerge_v3 python analyze_factorwise_geometry.py
      -> results/phase3/factorwise_geometry.json
"""
from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

import torch
from peft.utils.merge_utils import dare_linear, dare_ties, magnitude_prune, task_arithmetic, ties

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drift_theory as dt  # noqa: E402

ROOT = dt.ROOT
BASES = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
COHORTS = ["seed1", "seed2", "seed3", "indep1", "indep2", "indep3"]
TASKS = ["gsm8k", "alpaca", "magicoder", "flores"]
S = 2.0                                       # alpha / r = 32 / 16
RULES = {
    "linear": lambda t, w: task_arithmetic(t, w),
    "ties": lambda t, w: ties(t, w, 0.2, "total"),
    "dare_linear": lambda t, w: dare_linear(t, w, 0.2),
    "dare_ties": lambda t, w: dare_ties(t, w, 0.2, "total"),
    "magnitude_prune": lambda t, w: magnitude_prune(t, w, 0.5),
}
# the evaluation's mean-equivalent weights (merging/factorwise.py)
WEIGHT = {"linear": 1 / 16, "dare_linear": 1 / 16, "magnitude_prune": 1 / 16,
          "ties": 1.0, "dare_ties": 1.0}


def main() -> int:
    torch.set_default_dtype(torch.float32)
    out = {}
    for b in BASES:
        for c in COHORTS:
            paths = [ROOT / "artifacts" / "lora" / b / t / c / "adapter_model.safetensors" for t in TASKS]
            loaded = [dt.load_ab(p) for p in paths]
            keys = dt.layer_keys(loaded[0][0])
            res = {}
            for rule, fn in RULES.items():
                torch.manual_seed(20260518)
                w = torch.full((4,), math.sqrt(WEIGHT[rule] * S))
                ratio, cos, aratio = [], [], []
                for k in keys:
                    As = [A[k].float() for A, _ in loaded]
                    Bs = [B[k].float() for _, B in loaded]
                    Am = fn(As, w)
                    Bm = fn(Bs, w)
                    U = Bm @ Am
                    M = sum(S * Bt @ At for At, Bt in zip(As, Bs)) / 4
                    ratio.append(float(U.norm() / M.norm()))
                    cos.append(float((U * M).sum() / (U.norm() * M.norm() + 1e-30)))
                    aratio.append(float(Am.norm() / st.mean(float(A.norm()) for A in As)))
                res[rule] = {"ratio": st.median(ratio), "cos": st.median(cos),
                             "a_ratio": st.median(aratio)}
            out[f"{b}|{c}"] = res
            print(b, c, " ".join(f"{r}: x{v['ratio']:.2f} cos {v['cos']:.2f}"
                                 for r, v in res.items()), flush=True)
    (ROOT / "results" / "phase3" / "factorwise_geometry.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
