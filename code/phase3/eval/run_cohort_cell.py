"""One (base, cohort) unit of notes/prereg_twosided_2026-12-02.md.

Loads the base model and the four adapters once and runs every rule in turn.
Each rule writes one JSON, so a killed job resumes at the next rule. `_DONE`
appears when the unit is complete.

  python code/phase3/eval/run_cohort_cell.py --base llama31_8b --cohort seed1
  python code/phase3/eval/run_cohort_cell.py --base llama31_8b --cohort seed1 --only refs
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from eval import batched as bt
from eval.continuous import continuous_generate
from eval.twosided_select import SCALES, SELECT, TEST, excess, select_scale, worst
from merging.dense import applied, dense_updates
from merging.factorwise import RULES, merge_peft_factorwise
from merging.peft_model_view import PeftModelView
from merging.registry import REGISTRY
from utils.io_helpers import write_result
from utils.pbs_env import assert_env

ROOT = Path(os.environ["PROJECT_ROOT"])
MODELS = {"llama31_8b": "Llama-3.1-8B-Instruct", "mistral_7b": "Mistral-7B-Instruct-v0.3",
          "qwen25_7b": "Qwen2.5-7B-Instruct", "yi15_9b": "Yi-1.5-9B-Chat"}
TASKS = [("gsm8k", "gsm8k"), ("alpaca", "alpaca"), ("magicoder", "magicoder"),
         ("translation", "flores")]           # (task name, adapter directory)
SEED = 20260518
MAX_LEN, MAX_NEW, N_GSM8K, SLOTS = 1024, 1024, 500, 64
MERGED = "__merged__"

# rule tag -> (kind, spec). Product and solver rules go through the registry at
# rank 16, factor-wise rules through PEFT, dense rules through merging/dense.py.
PRODUCT = {
    "mean": ("task_arithmetic", {}, SCALES),
    "ties": ("ties", {"density": 0.2, "majority_sign_method": "total"}, SCALES),
    "dare": ("dare", {"density": 0.2, "seed": SEED}, SCALES),
    "dare_ties": ("dare_ties", {"dare_density": 0.2, "ties_density": 0.2,
                                "majority_sign_method": "total", "seed": SEED}, SCALES),
    "magprune": ("magnitude_prune", {"density": 0.5}, SCALES),
    "knots_ties": ("knots", {"inner_combination": "ties", "density": 0.2}, (1,)),
    "tvq_b2": ("tvq", {"rate_bits": 2}, (1,)),
    "regmean_1e-6": ("regmean", {"ridge_lambda": 1e-6}, (1,)),
    "regmean_0.01": ("regmean", {"ridge_lambda": 0.01}, (1,)),
    "wudi_pub": ("wudi", {"mode": "adam", "iters": 300, "lr": 1e-5}, (1,)),
    "wudi_cf": ("wudi", {"mode": "closed", "omega": 1e-6}, (1,)),
}
FW_DENSITY = {"linear": None, "ties": 0.2, "dare_linear": 0.2, "dare_ties": 0.2,
              "magnitude_prune": 0.5}
DENSE = {"dense_mean": "mean", "dense_sum": "sum", "dense_wudi_pub": "wudi_adam",
         "dense_wudi_cf": "wudi_closed"}
JOBS = (["refs", "mean"] + [f"fw_{r}" for r in RULES] + ["dense_mean", "dense_sum",
        "wudi_pub", "dense_wudi_pub", "wudi_cf", "dense_wudi_cf", "regmean_1e-6",
        "regmean_0.01", "ties", "dare", "dare_ties", "magprune", "knots_ties", "tvq_b2"])


class Unit:
    def __init__(self, base, cohort, n_nll=None, n_gen=None):
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.base, self.cohort = base, cohort
        bdir = ROOT / "models" / MODELS[base]
        self.dirs = [str(ROOT / "artifacts" / "lora" / base / d / cohort) for _, d in TASKS]
        # The tokeniser saved with the adapters, which is the one they were trained
        # with. Yi's base-model tokeniser puts an extra piece before the newline
        # after <|im_end|>; for the other three bases the two are identical.
        self.tok = AutoTokenizer.from_pretrained(
            ROOT / "artifacts" / "lora" / base / "gsm8k" / "seed1")
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            bdir, dtype=torch.bfloat16, device_map="cuda:0",
            attn_implementation="sdpa", low_cpu_mem_usage=True)
        self.names = [t for t, _ in TASKS]
        model = PeftModel.from_pretrained(model, self.dirs[0], adapter_name=self.names[0])
        for n, d in zip(self.names[1:], self.dirs[1:]):
            model.load_adapter(d, adapter_name=n)
        model.eval()
        self.model, self.view = model, PeftModelView(model)
        print(f"[unit] {base}/{cohort} loaded in {time.time()-t0:.0f}s, "
              f"{len(self.view.layer_names())} LoRA layers", flush=True)
        d = json.loads((ROOT / "data" / "twosided_eval.json").read_text())
        self.data, self.overlap = d["eval"], d["overlap"]
        self.humaneval = d["humaneval"]
        self.gsm = self.data["gsm8k"][:N_GSM8K]
        if n_nll:                             # smoke test only
            self.data = {t: v[:n_nll // 2] + v[500:500 + n_nll // 2] for t, v in self.data.items()}
        if n_gen:
            self.gsm, self.humaneval = self.gsm[:n_gen], self.humaneval[:n_gen]
        self.enc = {t: [bt._encode_pair(self.tok, ex, MAX_LEN) for ex in v]
                    for t, v in self.data.items()}

    def nll(self, tasks=None):
        return {t: bt.batched_nll(self.model, self.tok, self.data[t], MAX_LEN, encoded=self.enc[t])
                for t in (tasks or self.names)}

    def gen(self, prompts):
        return continuous_generate(self.model, self.tok, prompts, MAX_NEW, slots=SLOTS)

    def gsm8k(self):
        return bt.score_gsm8k(self.gen([e["prompt"] for e in self.gsm]), self.gsm)

    def he(self):
        return bt.score_humaneval(self.gen([bt.humaneval_prompt(e) for e in self.humaneval]),
                                  self.humaneval)

    def accuracy(self):
        # one stream, so only one tail of long answers has to be waited for
        n = len(self.gsm)
        g = self.gen([e["prompt"] for e in self.gsm]
                     + [bt.humaneval_prompt(e) for e in self.humaneval])
        a, b = bt.score_gsm8k(g[:n], self.gsm), bt.score_humaneval(g[n:], self.humaneval)
        return {"gsm8k": {**bt.summarise(a), "rows": a}, "humaneval": {**bt.summarise(b), "rows": b}}

    def set_scale(self, c):
        for m in self.view._layers.values():
            m.scaling[MERGED] = float(c)


def run_refs(u):
    out = {"own_nll": {}, "base_nll": None, "acc": {}}
    for t in u.names:
        u.model.set_adapter(t)
        out["own_nll"][t] = u.nll([t])[t]
        if t == "gsm8k":
            r = u.gsm8k()
            out["acc"]["own_gsm8k"] = {**bt.summarise(r), "rows": r}
        if t == "magicoder":
            r = u.he()
            out["acc"]["own_humaneval"] = {**bt.summarise(r), "rows": r}
    with u.model.disable_adapter():
        out["base_nll"] = u.nll()
        if u.cohort == "seed1":               # the base model is the same in every cohort
            out["acc"]["base"] = u.accuracy()
    return out


def run_rule(u, tag, own):
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    t0, diag, weight = time.time(), None, None
    if tag in DENSE:
        updates, diag = dense_updates(u.view, u.names, DENSE[tag])
        t_merge = time.time() - t0
        with applied(u.view, updates):
            nll = {1: u.nll()}
            acc = {1: u.accuracy()}
        return {"kind": "dense", "rule": DENSE[tag], "nll": nll, "acc": acc, "selected": 1,
                "select_worst": None, "merge_diagnostics": diag, "merge_seconds": t_merge}
    if tag.startswith("fw_"):
        rule = tag[3:]
        weight = merge_peft_factorwise(u.view, u.names, MERGED, rule, FW_DENSITY[rule], SEED)
        kind, spec, scales = "factorwise", {"combination_type": rule, "density": FW_DENSITY[rule]}, SCALES
    else:
        method, kw, scales = PRODUCT[tag]
        REGISTRY[method](u.view, u.names, [1.0 / len(u.names)] * len(u.names), MERGED, **kw)
        kind, spec = "product", {"method": method, **kw}
        if method == "wudi":
            from merging import wudi as _w
            diag = dict(_w.DIAGNOSTICS)
    t_merge = time.time() - t0
    u.model.set_adapter(MERGED)
    nll = {}
    for c in scales:
        u.set_scale(c)
        nll[c] = u.nll()
        print(f"  [{tag}] c={c} worst excess, selection half "
              f"{worst(excess(nll[c], own, u.overlap, SELECT)):.4f}", flush=True)
    sel, sw = select_scale(nll, own, u.overlap)
    acc = {}
    for c in sorted({sel, 1} if tag == "mean" else {sel}):
        u.set_scale(c)
        acc[c] = u.accuracy()
    u.set_scale(1)
    u.model.set_adapter(u.names[0])
    u.model.delete_adapter(MERGED)
    return {"kind": kind, "rule": spec, "peft_weight": weight, "nll": nll, "acc": acc,
            "selected": sel, "select_worst": sw, "merge_diagnostics": diag,
            "merge_seconds": t_merge}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, choices=list(MODELS))
    p.add_argument("--cohort", required=True)
    p.add_argument("--only", default="", help="comma list of jobs; no _DONE is written")
    p.add_argument("--smoke", action="store_true", help="tiny data, separate directory")
    a = p.parse_args()
    if not a.only and not a.smoke and not (ROOT / "logs" / f"GATE_PASSED_{a.base}").exists():
        raise SystemExit(f"{a.base} has not passed the gate")
    env = assert_env(min_free_gb=30.0)
    root = ROOT / "results" / "phase3" / ("twosided_smoke" if a.smoke else "twosided")
    out = root / f"{a.base}__{a.cohort}"
    out.mkdir(parents=True, exist_ok=True)
    jobs = a.only.split(",") if a.only else JOBS
    bad = [j for j in jobs if j not in JOBS]
    if bad:
        raise SystemExit(f"unknown jobs {bad}")
    u = Unit(a.base, a.cohort, *((16, 4) if a.smoke else (None, None)))
    if a.smoke:
        # examples 0-7 and 8-15 stand in for the two halves
        import eval.twosided_select as ts
        ts.TEST, ts.SELECT = range(0, 8), range(8, 16)
        globals()["TEST"], globals()["SELECT"] = ts.TEST, ts.SELECT
        u.overlap = {t: [False] * 16 for t in u.names}
    meta = {"base": a.base, "cohort": a.cohort, "base_model": str(ROOT / "models" / MODELS[a.base]),
            "adapters": dict(zip(u.names, u.dirs)), "max_len": MAX_LEN, "max_new_tokens": MAX_NEW,
            "seed": SEED, "loader": "plain", "generation": f"continuous, {SLOTS} slots", "eos_token_ids": bt.eos_ids(u.model, u.tok), "env": env}
    # write_result stamps the HEAD of the old sanjay.g tree; this is the commit
    # deploy_v3.sh actually shipped.
    dep = ROOT / "code" / "phase3" / "DEPLOYED_FROM"
    meta["code_commit"] = dep.read_text().strip() if dep.exists() else "unknown"
    own = None
    for j in ["refs"] + [x for x in jobs if x != "refs"]:
        f = out / f"{j}.json"
        if not f.exists():
            t0 = time.time()
            res = run_refs(u) if j == "refs" else run_rule(u, j, own)
            write_result(f, {"job": j, **meta, **res}, config={"job": j, "base": a.base, "cohort": a.cohort})
            print(f"[unit] {a.base}/{a.cohort} {j} done in {time.time()-t0:.0f}s", flush=True)
            torch.cuda.empty_cache()
        if j == "refs":
            own = json.loads(f.read_text())["own_nll"]
    if not a.only:
        (out / "_DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z") + "\n")
    print("COHORT_CELL_DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
