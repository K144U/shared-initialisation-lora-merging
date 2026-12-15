"""One (base, cohort) unit of notes/prereg_rescale_2026-12-15.md.

Re-runs four rules of the second evaluation (notes/prereg_twosided_2026-12-02.md)
with the merged adapter's scaling c in {1/16, 1/8, 1/4, 1/2, 1}. The unit loader,
the merge calls with their arguments and seeds, the NLL and accuracy harness and
the selection of c on examples 500 to 999 are the second evaluation's own, from
run_cohort_cell.py and twosided_select.py.

Deviation of 2026-12-16 (see the registration): scoring one merged adapter a
second time in the same process does not reproduce the first scoring, although
no weight changes. So every scale is scored on a fresh merge, and the accuracy at
the selected scale is computed on a fresh merge too: every number is the first
pass over its own merge, as c = 1 was in the second evaluation. merge() below is
the merge block of run_cohort_cell.run_rule, line for line.

The own-adapter NLL that the excess is measured against is read from the unit's
refs.json of the second evaluation. Each rule writes one JSON, so a killed job
resumes at the next rule. `_DONE` appears when the unit is complete.

  python code/phase3/eval/run_rescale_cell.py --base llama31_8b --cohort seed1
  python code/phase3/eval/run_rescale_cell.py --base llama31_8b --cohort seed1 --smoke
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

import torch

import eval.run_cohort_cell as rcc
import eval.twosided_select as ts
from eval import batched as bt
from utils.io_helpers import write_result
from utils.pbs_env import assert_env

PREREG = "notes/prereg_rescale_2026-12-15.md"
RESCALES = (0.0625, 0.125, 0.25, 0.5, 1)
RULES = ("wudi_pub", "wudi_cf", "regmean_1e-6", "fw_dare_ties")


def merge(u, tag):
    """run_cohort_cell.run_rule's merge block: same seeds, calls and arguments.
    Returns (kind, spec, peft_weight, diagnostics, merge seconds)."""
    torch.manual_seed(rcc.SEED)
    torch.cuda.manual_seed_all(rcc.SEED)
    t0, diag, weight = time.time(), None, None
    if tag.startswith("fw_"):
        rule = tag[3:]
        weight = rcc.merge_peft_factorwise(u.view, u.names, rcc.MERGED, rule,
                                           rcc.FW_DENSITY[rule], rcc.SEED)
        kind, spec = "factorwise", {"combination_type": rule, "density": rcc.FW_DENSITY[rule]}
    else:
        method, kw, _ = rcc.PRODUCT[tag]
        rcc.REGISTRY[method](u.view, u.names, [1.0 / len(u.names)] * len(u.names), rcc.MERGED, **kw)
        kind, spec = "product", {"method": method, **kw}
        if method == "wudi":
            from merging import wudi as _w
            diag = dict(_w.DIAGNOSTICS)
    t_merge = time.time() - t0
    u.model.set_adapter(rcc.MERGED)
    return kind, spec, weight, diag, t_merge


def drop(u):
    """run_rule's clean-up: scale back to 1, leave the merged adapter, delete it."""
    u.set_scale(1)
    u.model.set_adapter(u.names[0])
    u.model.delete_adapter(rcc.MERGED)


def run_rule_fresh(u, tag, own):
    nll, diags, weights, secs = {}, [], [], []
    for c in RESCALES:
        t0 = time.time()
        kind, spec, weight, diag, t = merge(u, tag)
        u.set_scale(c)
        nll[c] = u.nll()
        # progress only: no score is printed, so watching the log reveals nothing
        # before the analyzer's reproduction gate has passed
        print(f"  [{tag}] c={c} merged and scored in {time.time() - t0:.0f}s", flush=True)
        drop(u)
        diags.append(diag); weights.append(weight); secs.append(t)
    sel, sw = ts.select_scale(nll, own, u.overlap)
    kind, spec, weight, diag, t = merge(u, tag)
    u.set_scale(sel)
    acc = {sel: u.accuracy()}
    drop(u)
    diags.append(diag); weights.append(weight); secs.append(t)
    return {"kind": kind, "rule": spec, "peft_weight": weights[0], "nll": nll, "acc": acc,
            "selected": sel, "select_worst": sw, "merge_diagnostics": diags[0],
            "merge_seconds": secs[0], "fresh_merge_per_scale": True, "merges": len(secs),
            "merge_seconds_each": secs,
            "merge_diagnostics_identical": all(d == diags[0] for d in diags),
            "peft_weight_identical": all(w == weights[0] for w in weights)}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, choices=list(rcc.MODELS))
    p.add_argument("--cohort", required=True)
    p.add_argument("--only", default="", help="comma list of rules; no _DONE is written")
    p.add_argument("--smoke", action="store_true", help="tiny data, separate directory")
    a = p.parse_args()
    root = rcc.ROOT
    src = root / "results" / "phase3" / "twosided" / f"{a.base}__{a.cohort}"
    if not (src / "_DONE").exists():
        raise SystemExit(f"{src} is not a finished unit of the second evaluation")
    jobs = a.only.split(",") if a.only else list(RULES)
    bad = [j for j in jobs if j not in RULES]
    if bad:
        raise SystemExit(f"unknown rules {bad}")
    env = assert_env(min_free_gb=30.0)
    out = root / "results" / "phase3" / ("rescale_smoke" if a.smoke else "rescale") / f"{a.base}__{a.cohort}"
    out.mkdir(parents=True, exist_ok=True)

    refs_path = src / "refs.json"
    refs_bytes = refs_path.read_bytes()
    own = json.loads(refs_bytes)["own_nll"]

    u = rcc.Unit(a.base, a.cohort, *((16, 4) if a.smoke else (None, None)))
    if a.smoke:
        # as in run_cohort_cell.py: examples 0-7 and 8-15 stand in for the two
        # halves, and the own-adapter NLL is recomputed on those examples
        ts.TEST, ts.SELECT = range(0, 8), range(8, 16)
        rcc.TEST, rcc.SELECT = ts.TEST, ts.SELECT
        u.overlap = {t: [False] * 16 for t in u.names}
        own = {}
        for t in u.names:
            u.model.set_adapter(t)
            own[t] = u.nll([t])[t]

    dep = root / "code" / "phase3" / "DEPLOYED_FROM"
    meta = {"base": a.base, "cohort": a.cohort, "prereg": PREREG, "scales": list(RESCALES),
            "deviation": "2026-12-16: every scale and the accuracy on a fresh merge",
            "base_model": str(root / "models" / rcc.MODELS[a.base]),
            "adapters": dict(zip(u.names, u.dirs)), "max_len": rcc.MAX_LEN,
            "max_new_tokens": rcc.MAX_NEW, "seed": rcc.SEED, "loader": "plain",
            "generation": f"continuous, {rcc.SLOTS} slots",
            "eos_token_ids": bt.eos_ids(u.model, u.tok), "env": env,
            "own_nll_from": None if a.smoke else str(refs_path.relative_to(root)),
            "own_nll_sha256": None if a.smoke else hashlib.sha256(refs_bytes).hexdigest(),
            "code_commit": dep.read_text().strip() if dep.exists() else "unknown"}
    for j in jobs:
        f = out / f"{j}.json"
        if f.exists():
            continue
        t0 = time.time()
        res = run_rule_fresh(u, j, own)
        write_result(f, {"job": j, **meta, **res},
                     config={"job": j, "base": a.base, "cohort": a.cohort, "scales": list(RESCALES),
                             "fresh_merge_per_scale": True})
        flag = "" if res["merge_diagnostics_identical"] and res["peft_weight_identical"] else \
            "  WARNING: merges differ between repeats"
        print(f"[rescale] {a.base}/{a.cohort} {j} done in {time.time()-t0:.0f}s{flag}", flush=True)
        torch.cuda.empty_cache()
    if not a.only:
        (out / "_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    print("RESCALE_CELL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
