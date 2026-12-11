#!/usr/bin/env python3
"""Decisions of notes/prereg_garg_2026-12-11.md. Each part is reported only when
all of its files exist; every Part F number is from the test half.

  python analyze_garg.py   (results/phase3 as synced from the cluster)
      -> results/phase3/garg_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "phase3"))
from eval.twosided_select import TEST, excess, mean_nll, worst  # noqa: E402

RES = ROOT / "results" / "phase3"
TS = RES / "twosided"
BASES = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
FX = ["seed1fx", "indep1fx"]
PRODUCT = ["mean", "ties", "dare", "dare_ties", "magprune"]


def part_f(overlap, geo):
    need = [TS / f"{b}__{c}" / j for b in BASES for c in FX
            for j in ["_DONE", "refs.json", "regmean_1e-6.json", "wudi_pub.json"]
            + [f"{r}.json" for r in PRODUCT]]
    missing = [str(p) for p in need if not p.exists()]
    if missing or geo is None or len(geo.get("F", {})) != 8:
        return {"refused": f"{len(missing)} files missing" + ("" if geo else "; no geometry")}
    R = {}
    for b in BASES:
        for c in FX:
            d = TS / f"{b}__{c}"
            refs = json.loads((d / "refs.json").read_text())
            own = refs["own_nll"]
            t = "translation"
            drop = 1 - mean_nll(own[t], overlap[t], TEST) / mean_nll(refs["base_nll"][t], overlap[t], TEST)
            rule = {}
            for r in ["regmean_1e-6", "wudi_pub"] + PRODUCT:
                x = json.loads((d / f"{r}.json").read_text())
                sel = x["selected"]
                nll = {int(k): v for k, v in x["nll"].items()}
                rule[r] = {"selected": sel,
                           "worst_c1": worst(excess(nll[1], own, overlap, TEST)),
                           "worst_sel": worst(excess(nll[sel], own, overlap, TEST)),
                           "gsm8k": x["acc"][str(sel)]["gsm8k"]["accuracy"]}
            R[b, c] = {"translation_drop": drop, "rules": rule,
                       "median_cos": geo["F"][f"{b}|{c}"]["median_cos"]}
    out = {"per_cohort": {f"{b}|{c}": v for (b, c), v in R.items()}}
    s, i = "seed1fx", "indep1fx"
    out["F1"] = {"holds": all(R[b, c]["translation_drop"] >= 0.05 for b in BASES for c in FX),
                 "drop": {f"{b}|{c}": R[b, c]["translation_drop"] for b in BASES for c in FX}}
    out["F2"] = {"holds": all(R[b, s]["median_cos"] > 0.9 and R[b, i]["median_cos"] < 0.1 for b in BASES)}
    f3 = {b: R[b, s]["rules"]["regmean_1e-6"]["worst_c1"] / R[b, i]["rules"]["regmean_1e-6"]["worst_c1"]
          for b in BASES}
    out["F3"] = {"holds": all(v >= 2 for v in f3.values()), "ratio": f3}
    f4 = {b: R[b, i]["rules"]["wudi_pub"]["gsm8k"] - R[b, s]["rules"]["wudi_pub"]["gsm8k"] for b in BASES}
    out["F4"] = {"holds": sum(v >= 0.10 for v in f4.values()) >= 3, "indep_minus_shared": f4}
    f5 = {f"{r}|{b}": R[b, s]["rules"][r]["worst_sel"] - R[b, i]["rules"][r]["worst_sel"]
          for r in PRODUCT for b in BASES}
    out["F5"] = {"holds": sum(abs(v) < 0.02 for v in f5.values()) >= 16,
                 "n_within": sum(abs(v) < 0.02 for v in f5.values()), "diff": f5}
    return out


def part_q(geo):
    keys =[(c, t) for c in ["s_sast", "s_sait", "s_iast", "indep1"] for t in ("rm1em6", "ta")] + \
           [(c, "rm1em6") for c in ["k_lr3", "k_amult4", "ki_lr3", "ki_amult4"]]
    paths = {k: RES / "eval_garg" / f"qwen25_7b__{k[1]}__{k[0]}.json" for k in keys}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing or geo is None or len(geo.get("Q", {})) != 8:
        return {"refused": f"{len(missing)} cells missing" + ("" if geo else "; no geometry")}
    E = {k: json.loads(p.read_text())["worst_task_excess"] for k, p in paths.items()}
    G = geo["Q"]
    SI, II = ["s_sast", "s_sait"], ["s_iast", "indep1"]
    out = {"excess": {f"{c}|{t}": v for (c, t), v in E.items()}, "geometry": G}
    out["Q1"] = {"holds": G["s_sast"]["median_cos"] >= 0.9 and G["s_sait"]["median_cos"] >= 0.9
                 and G["s_iast"]["median_cos"] <= 0.5}
    out["Q2"] = {"holds": all(G[a]["kappa"] >= 10 * G[b]["kappa"] for a in SI for b in II)}
    out["Q3"] = {"holds": all(E[a, "rm1em6"] >= 2 * E[b, "rm1em6"] and E[a, "rm1em6"] - E[b, "rm1em6"] >= 0.01
                              for a in SI for b in II)}
    ta = [E[c, "ta"] for c in SI + II]
    out["Q4"] = {"holds": max(ta) - min(ta) < 0.01, "spread": max(ta) - min(ta)}
    out["Q5"] = {"holds": all(G[c]["median_cos"] >= 0.9 for c in ("k_lr3", "k_amult4"))
                 and all(G[c]["median_cos"] <= 0.5 for c in ("ki_lr3", "ki_amult4"))}
    out["Q6"] = {"holds": E["k_lr3", "rm1em6"] >= 2 * E["ki_lr3", "rm1em6"]
                 and E["k_amult4", "rm1em6"] >= 2 * E["ki_amult4", "rm1em6"]}
    return out


def main() -> int:
    overlap = json.loads((ROOT / "data" / "twosided_eval.json").read_text())["overlap"] \
        if (ROOT / "data" / "twosided_eval.json").exists() else None
    gp = RES / "garg_geometry.json"
    geo = json.loads(gp.read_text()) if gp.exists() else None
    out = {"rules": "notes/prereg_garg_2026-12-11.md",
           "F": part_f(overlap, geo) if overlap else {"refused": "no data/twosided_eval.json"},
           "Q": part_q(geo)}
    for part in ("F", "Q"):
        p = out[part]
        if "refused" in p:
            print(f"Part {part}: REFUSING ({p['refused']})")
            continue
        for k, v in p.items():
            if isinstance(v, dict) and "holds" in v:
                print(f"Part {part} {k}: {'HOLDS' if v['holds'] else 'FAILS'}")
    (RES / "garg_summary.json").write_text(json.dumps(out, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
