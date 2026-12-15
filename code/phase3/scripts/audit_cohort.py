#!/usr/bin/env python3
"""Pre-merge audit of a LoRA cohort: Algorithm 1 of the paper, for any adapters.

Reads only the lora_A tensors of two or more PEFT adapters. It needs no base
model, no B factors, no data and no GPU.

    python code/phase3/scripts/audit_cohort.py ADAPTER ADAPTER [ADAPTER ...]
    python code/phase3/scripts/audit_cohort.py ADAPTER ... --sample 8 --json out.json

ADAPTER is a PEFT adapter folder (with adapter_model.safetensors) or the
.safetensors file itself.

For every pair of adapters and every LoRA module they share, the audit takes an
orthonormal basis of the row space of A (the adapter's input subspace), the
cosines of the principal angles between the two bases and their median. Per
pair it takes the median over modules. The cohort statistic is the maximum over
pairs, so a single pair that shares an initialisation is enough to flag the
cohort. The thresholds were fixed before any public cohort was measured:

    COLLAPSED      maximum pairwise cosine > 0.9
    SEPARATED      maximum pairwise cosine < 0.5
    INDETERMINATE  otherwise

A collapsed verdict means that least-squares merges whose matrix is built from
the adapters (adapter-only RegMean, WUDI-Merging, the exact interpolator) face
an ill-conditioned problem and failed in every collapsed cohort we merged. A
separated verdict does not mean such merges are safe: they also failed on most
separated public cohorts we merged, for other reasons. Averaging and
sparsifying merges do not depend on the verdict.

By default every shared module is read. --sample 8 reproduces the paper's
sample: every k-th entry of the sorted list of lora_A tensors, eight in all.
The per-module median uses torch.median (the lower median for an even count)
and the per-pair median uses statistics.median, as in the registered
implementation (reread_prevalence_maxpair.py).
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

COLLAPSED, SEPARATED = 0.9, 0.5


def load_A(path: Path) -> dict[str, torch.Tensor]:
    f = path / "adapter_model.safetensors" if path.is_dir() else path
    if not f.exists():
        raise SystemExit(f"no adapter_model.safetensors at {path}")
    w = load_file(str(f))
    A = {k: v.to(torch.float64) for k, v in w.items() if "lora_A" in k and v.dim() == 2}
    if not A:
        raise SystemExit(f"{f} holds no 2-D lora_A tensors")
    return A


def verdict(c: float) -> str:
    return "COLLAPSED" if c > COLLAPSED else "SEPARATED" if c < SEPARATED else "INDETERMINATE"


def audit(paths: list[Path], sample: int | None = None) -> dict:
    mats = [load_A(p) for p in paths]
    keys = sorted(set.intersection(*(set(m) for m in mats)))
    keys = [k for k in keys if len({m[k].shape[1] for m in mats}) == 1]   # same input size
    if not keys:
        raise SystemExit("the adapters share no LoRA module with a common input size")
    if sample:
        step = max(1, len(keys) // sample)
        keys = keys[::step][:sample]
    bases = []
    for m in mats:
        b = {}
        for k in keys:
            A = m[k]
            q = torch.linalg.qr(A.T)[0][:, :A.shape[0]]                  # d x r, row space of A
            b[k] = q
        bases.append(b)
    pairs = []
    for i, j in itertools.combinations(range(len(paths)), 2):
        cos, dist = [], []
        for k in keys:
            s = torch.linalg.svdvals(bases[i][k].T @ bases[j][k]).clamp(max=1.0)
            cos.append(float(s.median()))
            Ai, Aj = mats[i][k], mats[j][k]
            if Ai.shape == Aj.shape:
                dist.append(float((Ai - Aj).norm() / Ai.norm()))
        pairs.append({"pair": [str(paths[i]), str(paths[j])],
                      "median_cosine": statistics.median(cos),
                      "median_relative_A_distance": statistics.median(dist) if dist else None})
    cmax = max(p["median_cosine"] for p in pairs)
    return {"n_adapters": len(paths), "n_modules": len(keys), "modules_sample": sample,
            "max_pair_cosine": cmax,
            "n_collapsed_pairs": sum(p["median_cosine"] > COLLAPSED for p in pairs),
            "n_pairs": len(pairs), "verdict": verdict(cmax),
            "thresholds": {"collapsed_above": COLLAPSED, "separated_below": SEPARATED},
            "pairs": pairs}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("adapters", nargs="+", type=Path)
    ap.add_argument("--sample", type=int, default=None,
                    help="read this many modules spread over the sorted list (the paper used 8); default all")
    ap.add_argument("--json", type=Path, default=None, help="also write the result here")
    a = ap.parse_args()
    if len(a.adapters) < 2:
        raise SystemExit("an audit needs at least two adapters")
    r = audit(a.adapters, a.sample)
    w = max(len(str(p)) for p in a.adapters)
    for p in r["pairs"]:
        d = p["median_relative_A_distance"]
        print(f"{p['pair'][0]:<{w}}  {p['pair'][1]:<{w}}  cosine {p['median_cosine']:.3f}"
              + (f"  |A_i - A_j| / |A_i| {d:.3f}" if d is not None else ""))
    print(f"\n{r['n_adapters']} adapters, {r['n_modules']} modules, {r['n_pairs']} pairs; "
          f"maximum pairwise cosine {r['max_pair_cosine']:.3f}; "
          f"{r['n_collapsed_pairs']} pair(s) above {COLLAPSED}")
    print(f"verdict: {r['verdict']}")
    if r["verdict"] == "COLLAPSED":
        print("Least-squares merges built from these adapters (adapter-only RegMean, WUDI-Merging)\n"
              "are ill-conditioned here: use averaging, sparsifying or a data-built merge, or a\n"
              "ridge tuned on held-out data.")
    elif r["verdict"] == "SEPARATED":
        print("No shared initialisation. Solvers built from the adapters can still fail for other\n"
              "reasons; check a merge's output before using it.")
    if a.json:
        a.json.write_text(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
