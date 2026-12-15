"""One (base, cohort) unit of notes/prereg_rescale_2026-12-15.md.

Re-runs four rules of the second evaluation (notes/prereg_twosided_2026-12-02.md)
with the merged adapter's scaling c in {1/16, 1/8, 1/4, 1/2, 1}. Everything
else is the second evaluation's own code: the unit loader, the merge, the
seeds, the NLL and accuracy harness and the selection of c on examples 500 to
999 all come from run_cohort_cell.py and twosided_select.py, which this file
imports rather than copies. Only the list of scales differs.

The own-adapter NLL that the excess is measured against is read from the
unit's refs.json of the second evaluation, as that evaluation did. Each rule
writes one JSON, so a killed job resumes at the next rule. `_DONE` appears when
the unit is complete.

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


def use_rescales():
    """Point the second evaluation's rule table at the new scales. The rule, its
    keyword arguments and the code that merges and scores it are unchanged."""
    for tag in RULES:
        if tag in rcc.PRODUCT:
            method, kw, _ = rcc.PRODUCT[tag]
            rcc.PRODUCT[tag] = (method, kw, RESCALES)
    rcc.SCALES = RESCALES                  # the factor-wise branch reads this name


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
    use_rescales()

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
        res = rcc.run_rule(u, j, own)
        write_result(f, {"job": j, **meta, **res},
                     config={"job": j, "base": a.base, "cohort": a.cohort, "scales": list(RESCALES)})
        print(f"[rescale] {a.base}/{a.cohort} {j} selected c={res['selected']} "
              f"done in {time.time()-t0:.0f}s", flush=True)
        torch.cuda.empty_cache()
    if not a.only:
        (out / "_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    print("RESCALE_CELL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
