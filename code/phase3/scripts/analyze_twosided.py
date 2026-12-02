#!/usr/bin/env python3
"""Decisions of notes/prereg_twosided_2026-12-02.md. Refuses to report unless all
24 units carry _DONE and every rule file; every number is from the test half."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "phase3"))
from eval.twosided_select import TEST, excess, select_scale, worst  # noqa: E402

RES = ROOT / "results" / "phase3" / "twosided"
BASES = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
ARMS = {"shared": ["seed1", "seed2", "seed3"], "indep": ["indep1", "indep2", "indep3"]}
FW = ["linear", "ties", "dare_linear", "dare_ties", "magnitude_prune"]
RULES = (["mean"] + [f"fw_{r}" for r in FW] + ["dense_mean", "dense_sum", "wudi_pub",
         "dense_wudi_pub", "wudi_cf", "dense_wudi_cf", "regmean_1e-6", "regmean_0.01",
         "ties", "dare", "dare_ties", "magprune", "knots_ties", "tvq_b2"])


def avg(v):
    v = list(v)
    return sum(v) / len(v)


def load(res, overlap):
    """rows[base, cohort, rule]: selected scale, worst excess per scale, accuracy."""
    rows, refs = {}, {}
    missing = [f"{b}__{c}/{j}" for b in BASES for a in ARMS.values() for c in a
               for j in ["_DONE", "refs.json"] + [f"{r}.json" for r in RULES]
               if not (res / f"{b}__{c}" / j).exists()]
    if missing:
        raise SystemExit(f"REFUSING: {len(missing)} files missing, first {missing[:3]}")
    for b in BASES:
        for c in ARMS["shared"] + ARMS["indep"]:
            d = res / f"{b}__{c}"
            r = json.loads((d / "refs.json").read_text())
            own = r["own_nll"]
            refs[b, c] = {k: {m: v[m] for m in ("accuracy", "cut_rate", "n")}
                          for k, v in r["acc"].items() if "accuracy" in v}
            if "base" in r["acc"]:
                for t in ("gsm8k", "humaneval"):
                    v = r["acc"]["base"][t]
                    refs[b, c][f"base_{t}"] = {m: v[m] for m in ("accuracy", "cut_rate", "n")}
            for rule in RULES:
                x = json.loads((d / f"{rule}.json").read_text())
                nll = {int(k): v for k, v in x["nll"].items()}
                sel = select_scale(nll, own, overlap)[0] if len(nll) > 1 else 1
                assert sel == x["selected"], (b, c, rule)
                rows[b, c, rule] = {
                    "selected": sel,
                    "worst": {k: worst(excess(v, own, overlap, TEST)) for k, v in nll.items()},
                    "excess": excess(nll[sel], own, overlap, TEST),
                    "acc": {int(k): {t: {m: a[t][m] for m in ("accuracy", "cut_rate", "mean_new_tokens")}
                                     for t in a} for k, a in x["acc"].items()}}
    return rows, refs


def decide(rows, refs):
    W = lambda b, c, r, k=None: rows[b, c, r]["worst"][k or rows[b, c, r]["selected"]]
    A = lambda b, c, r, t="gsm8k": rows[b, c, r]["acc"][rows[b, c, r]["selected"]][t]["accuracy"]
    arm = lambda f, b, a, r: avg(f(b, c, r) for c in ARMS[a])
    gap = lambda f, b, r: arm(f, b, "indep", r) - arm(f, b, "shared", r)
    out = {}

    d1 = {f"{b}/{c}": W(b, c, "fw_linear", 1) - W(b, c, "dense_mean", 1)
          for b in BASES for c in ARMS["shared"]}
    out["F1"] = {"holds": sum(abs(v) <= 0.02 for v in d1.values()) >= 11, "diff": d1}

    f2 = {b: {"factorwise": gap(W, b, "fw_linear"), "product": gap(W, b, "mean")} for b in BASES}
    out["F2"] = {"holds": sum(v["factorwise"] >= 0.05 and v["product"] < 0.5 * v["factorwise"]
                              for v in f2.values()) >= 3, "gap": f2}

    f3 = {r: {b: gap(W, b, f"fw_{r}") for b in BASES} for r in FW}
    out["F3"] = {"holds": sum(sum(v > 0 for v in g.values()) >= 3 for g in f3.values()) >= 4, "gap": f3}

    f4 = {b: {a: arm(A, b, a, "fw_linear") - arm(A, b, a, "mean") for a in ARMS} for b in BASES}
    out["F4"] = {"holds": sum(v["indep"] <= -0.05 for v in f4.values()) >= 3
                 and sum(abs(v["shared"]) <= 0.03 for v in f4.values()) >= 3, "fw_minus_mean": f4}

    w1 = {b: -gap(A, b, "dense_wudi_pub") for b in BASES}           # shared - indep
    out["W1"] = {"holds": sum(v <= -0.10 for v in w1.values()) >= 3, "shared_minus_indep": w1}
    w2 = {b: -gap(A, b, "dense_sum") for b in BASES}
    out["W2"] = {"holds": sum(abs(v) < 0.10 for v in w2.values()) >= 3, "shared_minus_indep": w2}

    cuts = {}
    for (b, c, r), x in rows.items():
        for k, a in x["acc"].items():
            if a["gsm8k"]["accuracy"] > 0.10 and a["gsm8k"]["cut_rate"] > 0.05:
                cuts[f"{b}/{c}/{r}/c{k}"] = a["gsm8k"]
    for (b, c), x in refs.items():
        for k in ("own_gsm8k", "base_gsm8k"):
            if k in x and x[k]["accuracy"] > 0.10 and x[k]["cut_rate"] > 0.05:
                cuts[f"{b}/{c}/{k}"] = x[k]
    out["S1"] = {"holds": not cuts, "over_5pct_cut": cuts}

    s2 = {b: arm(A, b, "indep", "wudi_pub") - arm(A, b, "indep", "mean") for b in BASES}
    out["S2"] = {"holds": all(v <= 0.03 for v in s2.values()), "wudi_minus_mean": s2}
    return out


def table(rows):
    t = {}
    for r in RULES:
        for b in BASES:
            for a, cs in ARMS.items():
                x = [rows[b, c, r] for c in cs]
                t[f"{r}|{b}|{a}"] = {
                    "worst_excess": avg(v["worst"][v["selected"]] for v in x),
                    "worst_excess_c1": avg(v["worst"][1] for v in x),
                    "selected": [v["selected"] for v in x],
                    **{m: avg(v["acc"][v["selected"]][m]["accuracy"] for v in x)
                       for m in ("gsm8k", "humaneval")},
                    "gsm8k_cut": avg(v["acc"][v["selected"]]["gsm8k"]["cut_rate"] for v in x)}
    return t


def main() -> int:
    overlap = json.loads((ROOT / "data" / "twosided_eval.json").read_text())["overlap"]
    rows, refs = load(RES, overlap)
    dec = decide(rows, refs)
    out = {"decisions": dec, "table": table(rows),
           "refs": {f"{b}|{c}": v for (b, c), v in refs.items()},
           "overlap_flagged": {t: sum(v) for t, v in overlap.items()}}
    p = ROOT / "results" / "phase3" / "twosided_summary.json"
    p.write_text(json.dumps(out, indent=1))
    for k, v in dec.items():
        print(k, "HOLDS" if v["holds"] else "FAILS")
    print("wrote", p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
