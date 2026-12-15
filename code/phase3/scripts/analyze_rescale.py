#!/usr/bin/env python3
"""Decisions of notes/prereg_rescale_2026-12-15.md.

Refuses to report unless all 24 units carry _DONE and every rule file. Then
runs the reproduction gate: at c = 1 every rule must give its second-evaluation
worst-task excess on the test half within 0.01 nats, on every cohort. If any
does not, it prints only the gate and stops, as the registration requires.
Every reported number is from the test half (examples 0 to 499); the scale is
re-selected here from the stored NLL on the selection half and checked against
the runner's choice.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "code" / "phase3"))
from eval.twosided_select import TEST, excess, select_scale, worst  # noqa: E402

RES = ROOT / "results" / "phase3" / "rescale"
OLD = ROOT / "results" / "phase3" / "twosided"
OUT = ROOT / "results" / "phase3" / "rescale_summary.json"
BASES = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
ARMS = {"shared": ["seed1", "seed2", "seed3"], "indep": ["indep1", "indep2", "indep3"]}
RULES = ["wudi_pub", "wudi_cf", "regmean_1e-6", "fw_dare_ties"]
SCALES = (0.0625, 0.125, 0.25, 0.5, 1.0)
GATE_TOL = 0.01


def avg(v):
    v = list(v)
    return sum(v) / len(v)


def by_scale(d):
    return {float(k): v for k, v in d.items()}


def main() -> int:
    missing = [f"{b}__{c}/{j}" for b in BASES for a in ARMS.values() for c in a
               for j in ["_DONE"] + [f"{r}.json" for r in RULES]
               if not (RES / f"{b}__{c}" / j).exists()]
    if missing:
        raise SystemExit(f"REFUSING: {len(missing)} files missing, first {missing[:3]}")
    overlap = json.loads((ROOT / "data" / "twosided_eval.json").read_text())["overlap"]

    rows, gate_fail, gate_max = {}, [], 0.0
    base_ref, avg_ref = {}, {}
    for b in BASES:
        for c in ARMS["shared"] + ARMS["indep"]:
            r = json.loads((OLD / f"{b}__{c}" / "refs.json").read_text())
            own = r["own_nll"]
            base_ref[b, c] = worst(excess(r["base_nll"], own, overlap, TEST))
            m = json.loads((OLD / f"{b}__{c}" / "mean.json").read_text())
            mn = by_scale(m["nll"])
            avg_ref[b, c] = worst(excess(mn[float(m["selected"])], own, overlap, TEST))
            for rule in RULES:
                x = json.loads((RES / f"{b}__{c}" / f"{rule}.json").read_text())
                nll = by_scale(x["nll"])
                if tuple(sorted(nll)) != SCALES:
                    raise SystemExit(f"{b}__{c}/{rule}: scales {sorted(nll)}")
                sel = select_scale(nll, own, overlap)[0]
                if sel != float(x["selected"]):
                    raise SystemExit(f"{b}__{c}/{rule}: runner chose {x['selected']}, analyzer {sel}")
                w = {s: worst(excess(v, own, overlap, TEST)) for s, v in nll.items()}
                y = json.loads((OLD / f"{b}__{c}" / f"{rule}.json").read_text())
                w_old = worst(excess(by_scale(y["nll"])[1.0], own, overlap, TEST))
                d = abs(w[1.0] - w_old)
                gate_max = max(gate_max, d)
                if not d <= GATE_TOL:
                    gate_fail.append({"unit": f"{b}__{c}", "rule": rule, "c1_now": w[1.0],
                                      "c1_second_evaluation": w_old, "diff": d})
                acc = {float(k): v for k, v in x["acc"].items()}[sel]
                rows[b, c, rule] = {"selected": sel, "worst_by_scale": w, "rescaled": w[sel],
                                    "gsm8k": acc["gsm8k"]["accuracy"],
                                    "humaneval": acc["humaneval"]["accuracy"],
                                    "gsm8k_cut": acc["gsm8k"]["cut_rate"]}

    if gate_fail:
        print(f"REPRODUCTION GATE FAILED on {len(gate_fail)} of {len(rows)} (unit, rule) pairs "
              f"(tolerance {GATE_TOL} nats). Nothing else is reported; find the cause and write "
              "it under Deviations in the registration first.")
        for g in gate_fail:
            print(f"  {g['unit']:22s} {g['rule']:14s} c=1 now {g['c1_now']:.4f} "
                  f"second evaluation {g['c1_second_evaluation']:.4f} diff {g['diff']:.4f}")
        return 2
    print(f"reproduction gate passed: largest |difference| at c = 1 is {gate_max:.5f} nats")

    agg = {}
    for b in BASES:
        for rule in RULES:
            k = {a: {"rescaled": avg(rows[b, c, rule]["rescaled"] for c in cs),
                     "gsm8k": avg(rows[b, c, rule]["gsm8k"] for c in cs),
                     "humaneval": avg(rows[b, c, rule]["humaneval"] for c in cs),
                     "at_c1": avg(rows[b, c, rule]["worst_by_scale"][1.0] for c in cs),
                     "selected": [rows[b, c, rule]["selected"] for c in cs],
                     "base_model": avg(base_ref[b, c] for c in cs),
                     "averaging_selected": avg(avg_ref[b, c] for c in cs)}
                 for a, cs in ARMS.items()}
            k["ratio"] = k["shared"]["rescaled"] / k["indep"]["rescaled"]
            k["ratio_at_c1"] = k["shared"]["at_c1"] / k["indep"]["at_c1"]
            k["gsm8k_gap_points"] = 100 * (k["indep"]["gsm8k"] - k["shared"]["gsm8k"])
            agg[b, rule] = k

    def ratio_at_least_2(rule):
        return [b for b in BASES if agg[b, rule]["ratio"] >= 2]

    dec = {}
    r1_ratio = ratio_at_least_2("wudi_pub")
    r1_gap = [b for b in BASES if agg[b, "wudi_pub"]["gsm8k_gap_points"] >= 10]
    dec["R1"] = {"holds": len(r1_ratio) >= 3 and len(r1_gap) >= 3,
                 "bases_ratio_ge_2": r1_ratio, "bases_gsm8k_gap_ge_10": r1_gap}
    for name, rule in (("R2", "wudi_cf"), ("R3", "regmean_1e-6")):
        bs = ratio_at_least_2(rule)
        dec[name] = {"holds": len(bs) >= 3, "bases_ratio_ge_2": bs}
    three = ["llama31_8b", "qwen25_7b", "yi15_9b"]
    sel_below = all(rows[b, c, "fw_dare_ties"]["selected"] < 1 for b in three for c in ARMS["shared"])
    r4_ratio = [b for b in three if agg[b, "fw_dare_ties"]["ratio"] < 2]
    dec["R4"] = {"holds": sel_below and len(r4_ratio) >= 2,
                 "selected_below_1_on_every_shared_cohort": sel_below, "bases_ratio_lt_2": r4_ratio}
    mi = "mistral_7b"
    sel_mi = all(rows[mi, c, "fw_dare_ties"]["selected"] < 1 for cs in ARMS.values() for c in cs)
    close = {a: agg[mi, "fw_dare_ties"][a]["rescaled"] <= agg[mi, "fw_dare_ties"][a]["averaging_selected"] + 0.05
             for a in ARMS}
    dec["R5"] = {"holds": sel_mi and all(close.values()),
                 "selected_below_1_on_all_six": sel_mi, "within_0.05_of_averaging": close}

    print(f"\n{'base':12s} {'rule':14s} {'shared':>8s} {'indep':>8s} {'ratio':>6s} "
          f"{'at c=1':>7s} {'GSM8K sh/ind':>14s}  selected c (shared | indep)")
    for b in BASES:
        for rule in RULES:
            k = agg[b, rule]
            print(f"{b:12s} {rule:14s} {k['shared']['rescaled']:8.4f} {k['indep']['rescaled']:8.4f} "
                  f"{k['ratio']:6.2f} {k['ratio_at_c1']:7.2f} "
                  f"{k['shared']['gsm8k']:6.3f}/{k['indep']['gsm8k']:.3f}  "
                  f"{k['shared']['selected']} | {k['indep']['selected']}")
        print(f"{'':12s} base model worst excess {agg[b, RULES[0]]['shared']['base_model']:.4f} / "
              f"{agg[b, RULES[0]]['indep']['base_model']:.4f}; averaging at its selected c "
              f"{agg[b, RULES[0]]['shared']['averaging_selected']:.4f} / "
              f"{agg[b, RULES[0]]['indep']['averaging_selected']:.4f}")
    print()
    for name, d in dec.items():
        print(f"{name}: {'HOLDS' if d['holds'] else 'FAILS'}  " +
              ", ".join(f"{k}={v}" for k, v in d.items() if k != "holds"))

    OUT.write_text(json.dumps({
        "prereg": "notes/prereg_rescale_2026-12-15.md", "gate_max_diff_c1": gate_max,
        "decisions": dec,
        "aggregate": {f"{b}|{r}": v for (b, r), v in agg.items()},
        "rows": {f"{b}|{c}|{r}": v for (b, c, r), v in rows.items()}}, indent=1, default=str))
    print(f"\nwrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
