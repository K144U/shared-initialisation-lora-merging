"""Gate diagnosis for prereg_rescale (not a registered cell; writes nothing under
results/). For one unit and some rules: merge exactly as run_cohort_cell.run_rule
does, then score at c = 1 (a) right after the merge, (b) again with the same
weights, (c) after scoring at another scale, (d) after deleting and re-merging.
Compares each with the stored second-evaluation and rescale c = 1 values. Only
c = 1 numbers are printed."""
import json, sys, time
from pathlib import Path
import torch
sys.path.insert(0, "code/phase3")
import eval.run_cohort_cell as rcc
from eval.twosided_select import TEST, excess, worst
from merging.factorwise import merge_peft_factorwise
from merging.registry import REGISTRY
from utils.pbs_env import assert_env

b, c, rules = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
env = assert_env(min_free_gb=30.0)
R = rcc.ROOT / "results" / "phase3"
src = R / "twosided" / f"{b}__{c}"
own = json.loads((src / "refs.json").read_text())["own_nll"]
u = rcc.Unit(b, c)
print("env", env, flush=True)


def merge(tag):
    torch.manual_seed(rcc.SEED)
    torch.cuda.manual_seed_all(rcc.SEED)
    if tag.startswith("fw_"):
        merge_peft_factorwise(u.view, u.names, rcc.MERGED, tag[3:], rcc.FW_DENSITY[tag[3:]], rcc.SEED)
    else:
        method, kw, _ = rcc.PRODUCT[tag]
        REGISTRY[method](u.view, u.names, [1.0 / len(u.names)] * len(u.names), rcc.MERGED, **kw)
    u.model.set_adapter(rcc.MERGED)


def drop():
    u.set_scale(1)
    u.model.set_adapter(u.names[0])
    u.model.delete_adapter(rcc.MERGED)


def cmp(x, y):
    same = sum(p == q for t in x for p, q in zip(x[t], y[t]))
    tot = sum(len(x[t]) for t in x)
    g = abs(worst(excess(x, own, u.overlap, TEST)) - worst(excess(y, own, u.overlap, TEST)))
    return f"{same:4d}/{tot} examples bit-identical, gate quantity differs by {g:.4f}"


for tag in rules:
    old = json.loads((src / f"{tag}.json").read_text())["nll"]["1"]
    new = {float(k): v for k, v in json.loads((R / "rescale" / f"{b}__{c}" / f"{tag}.json").read_text())["nll"].items()}[1.0]
    t0 = time.time()
    merge(tag); u.set_scale(1); a = u.nll()
    a2 = u.nll()
    u.set_scale(0.0625); u.nll(); u.set_scale(1); a3 = u.nll()
    drop(); merge(tag); u.set_scale(1); a4 = u.nll()
    drop()
    print(f"== {b}/{c} {tag} ({time.time()-t0:.0f}s), worst excess at c=1 now {worst(excess(a, own, u.overlap, TEST)):.4f}", flush=True)
    print("  same weights scored twice        :", cmp(a, a2), flush=True)
    print("  after scoring another scale      :", cmp(a, a3), flush=True)
    print("  after deleting and re-merging    :", cmp(a, a4), flush=True)
    print("  vs second evaluation (stored)    :", cmp(a, old), flush=True)
    print("  vs rescale run (stored)          :", cmp(a, new), flush=True)
    print("  second evaluation vs rescale run :", cmp(old, new), flush=True)
    torch.cuda.empty_cache()
