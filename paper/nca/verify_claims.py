#!/usr/bin/env python3
"""Recompute every second-evaluation number the JIIS main text states, from
results/phase3/twosided_summary.json (the registered analysis) and
results/phase3/twosided_percohort.json (the same runs, cohorts kept apart).

    python paper/jiis/verify_claims.py

Each line prints the claim as the paper states it and the value recomputed
here. "OK" means they agree at the precision the paper shows. Numbers from the
first evaluation are traced in notes/claims_ledger_2026-10-26.md.
"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[2] / "results" / "phase3"
S = json.loads((RES / "twosided_summary.json").read_text())
PC = json.loads((RES / "twosided_percohort.json").read_text())["rows"]
T, REFS = S["table"], S["refs"]
B = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
ARMS = {"shared": ["seed1", "seed2", "seed3"], "indep": ["indep1", "indep2", "indep3"]}
AVG_FAMILY = ["mean", "ties", "dare", "dare_ties", "magprune", "knots_ties", "tvq_b2"]
ALL_RULES = sorted({k.split("|")[0] for k in T})
bad = 0


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def check(name, stated, got, ok):
    global bad
    bad += not ok
    print(f"{'OK ' if ok else 'BAD'} {name}: paper {stated} | data {got}")


def t(rule, b, arm, key):
    return T[f"{rule}|{b}|{arm}"][key]


def r3(x):
    return f"{x:.3f}"


# base models, own adapters
base = [REFS[f"{b}|seed1"]["base_gsm8k"]["accuracy"] for b in B]
check("base GSM8K", "0.778 0.500 0.852 0.792", " ".join(map(r3, base)),
      [r3(x) for x in base] == ["0.778", "0.500", "0.852", "0.792"])
own = {b: mean(REFS[f"{b}|{c}"]["own_gsm8k"]["accuracy"] for a in ARMS.values() for c in a) for b in B}
beats = [b for b in B if own[b] > REFS[f"{b}|seed1"]["base_gsm8k"]["accuracy"]]
check("GSM8K adapter beats base on only 1 of 4", "1 (Mistral)", beats, beats == ["mistral_7b"])

# dense published WUDI
sh = [t("dense_wudi_pub", b, "shared", "gsm8k") for b in B]
ind = [t("dense_wudi_pub", b, "indep", "gsm8k") for b in B]
check("dense WUDI GSM8K shared", "0.029 0.001 0.637 0.164", " ".join(map(r3, sh)),
      [r3(x) for x in sh] == ["0.029", "0.001", "0.637", "0.164"])
check("dense WUDI GSM8K indep", "0.688 0.255 0.793 0.731", " ".join(map(r3, ind)),
      [r3(x) for x in ind] == ["0.688", "0.255", "0.793", "0.731"])
he = [t("dense_wudi_pub", b, "shared", "humaneval") for b in B[:2]]
check("dense WUDI HumanEval zero on shared Llama, Mistral", "0 0", he, all(x == 0 for x in he))
rat = [t("dense_wudi_pub", b, "shared", "worst_excess") / t("dense_wudi_pub", b, "indep", "worst_excess") for b in B]
check("dense WUDI NLL ratios", "16.9 45.3 5.8 3.9", " ".join(f"{x:.1f}" for x in rat),
      [f"{x:.1f}" for x in rat] == ["16.9", "45.3", "5.8", "3.9"])
gap = max(abs(t("wudi_pub", b, a, "gsm8k") - t("dense_wudi_pub", b, a, "gsm8k")) for b in B for a in ARMS)
check("rank-16 WUDI within 0.027 of dense", "0.027", r3(gap), r3(gap) == "0.027")
gap = max(abs(t("dense_sum", b, "shared", "gsm8k") - t("dense_sum", b, "indep", "gsm8k")) for b in B)
check("dense sum shared vs indep, at most (points)", "5.2", f"{100*gap:.1f}", f"{100*gap:.1f}" == "5.2")
cf = []
for r in ["wudi_cf", "dense_wudi_cf"]:
    cf += [t(r, b, "shared", "worst_excess") / t(r, b, "indep", "worst_excess") for b in B]
check("closed form NLL ratios, dense and truncated", "4.4 to 126", f"{min(cf):.1f} to {max(cf):.0f}",
      (f"{min(cf):.1f}", f"{max(cf):.0f}") == ("4.4", "126"))
cfs = max(t(r, b, "shared", "gsm8k") for r in ["wudi_cf", "dense_wudi_cf"] for b in B)
check("closed form GSM8K on shared, at most", "0.147", r3(cfs), r3(cfs) == "0.147")
# table rows
for rule, lo_hi, sh_rng, in_rng in [
        ("dense_wudi_pub", ("3.9", "45.3"), ("0.001", "0.637"), ("0.255", "0.793")),
        ("dense_wudi_cf", ("6.1", "126"), ("0.007", "0.036"), ("0.261", "0.794")),
        ("regmean_1e-6", ("1.8", "68"), ("0.005", "0.503"), ("0.253", "0.779"))]:
    rr = [t(rule, b, "shared", "worst_excess") / t(rule, b, "indep", "worst_excess") for b in B]
    fmt = (lambda x: f"{x:.1f}") if max(rr) < 100 else (lambda x: f"{x:.0f}")
    got = (f"{min(rr):.1f}", f"{max(rr):.1f}" if max(rr) < 60 else f"{max(rr):.0f}")
    check(f"table {rule} NLL ratio", " to ".join(lo_hi), " to ".join(got), got == lo_hi)
    s = [t(rule, b, "shared", "gsm8k") for b in B]
    i = [t(rule, b, "indep", "gsm8k") for b in B]
    got = (r3(min(s)), r3(max(s)), r3(min(i)), r3(max(i)))
    check(f"table {rule} GSM8K ranges", sh_rng + in_rng, got, got == sh_rng + in_rng)

# adapter-only RegMean
rat = [t("regmean_1e-6", b, "shared", "worst_excess") / t("regmean_1e-6", b, "indep", "worst_excess") for b in B]
check("RegMean 1e-6 NLL ratios", "4.9 68 9.2 1.8", " ".join(f"{x:.1f}" for x in rat),
      [f"{x:.1f}" for x in rat][0] == "4.9" and round(rat[1]) == 68 and [f"{x:.1f}" for x in rat][2:] == ["9.2", "1.8"])
rat = [t("regmean_0.01", b, "shared", "worst_excess") / t("regmean_0.01", b, "indep", "worst_excess") for b in B]
check("RegMean 0.01 NLL ratios", "1.6 to 3.4", f"{min(rat):.1f} to {max(rat):.1f}",
      (f"{min(rat):.1f}", f"{max(rat):.1f}") == ("1.6", "3.4"))
v = {b: t("regmean_0.01", b, "shared", "gsm8k") for b in B}
check("RegMean 0.01 shared GSM8K Llama Yi Qwen Mistral", "0.455 0.625 0.743 0.033",
      " ".join(r3(v[b]) for b in ["llama31_8b", "yi15_9b", "qwen25_7b", "mistral_7b"]),
      [r3(v[b]) for b in ["llama31_8b", "yi15_9b", "qwen25_7b", "mistral_7b"]] == ["0.455", "0.625", "0.743", "0.033"])

# averaging and sparsifying family
d = max(abs(t(r, b, "shared", "worst_excess") - t(r, b, "indep", "worst_excess")) for r in AVG_FAMILY for b in B)
check("averaging family worst-excess difference at most", "0.016", r3(d), r3(d) == "0.016")
rr = [t(r, b, "shared", "worst_excess") / t(r, b, "indep", "worst_excess") for r in AVG_FAMILY for b in B]
check("averaging family NLL ratio range", "0.90 to 1.47", f"{min(rr):.2f} to {max(rr):.2f}",
      (f"{min(rr):.2f}", f"{max(rr):.2f}") == ("0.90", "1.47"))
exc = []
for r in AVG_FAMILY:
    for b in B:
        for k in ["gsm8k", "humaneval"]:
            dd = t(r, b, "shared", k) - t(r, b, "indep", k)
            if abs(dd) > 0.05:
                exc.append((r, b, k, round(100 * dd, 1)))
check("averaging family within 5 points", "52 of 56", f"{56-len(exc)} of 56: exceptions {exc}", len(exc) == 4)
g_exc = [e for e in exc if e[2] == "gsm8k"]
check("Table 3 averaging row, GSM8K within 5 points", "27 of 28", f"{28-len(g_exc)} of 28", 28 - len(g_exc) == 27)
sel = (T["ties|llama31_8b|shared"]["selected"], T["ties|llama31_8b|indep"]["selected"])
check("TIES Llama selected scales shared / indep", "c=2 / c=1", sel, set(sel[0]) == {2} and set(sel[1]) == {1})
a1 = mean(PC[f"llama31_8b|{c}|mean"]["acc_by_scale"]["1"]["gsm8k"]["accuracy"] for a in ARMS.values() for c in a)
a4 = mean(PC[f"llama31_8b|{c}|mean"]["acc_by_scale"]["4"]["gsm8k"]["accuracy"] for a in ARMS.values() for c in a)
check("Llama averaging GSM8K at c=1 / c=4", "0.78 / 0.58", f"{a1:.2f} / {a4:.2f}", (f"{a1:.2f}", f"{a4:.2f}") == ("0.78", "0.58"))

# factor-wise
w1 = {a: [mean(PC[f"{b}|{c}|fw_linear"]["worst_by_scale"]["1"] for c in cs) for b in B] for a, cs in ARMS.items()}
check("PEFT linear c=1 worst excess indep", "0.35 to 0.57", f"{min(w1['indep']):.2f} to {max(w1['indep']):.2f}",
      (f"{min(w1['indep']):.2f}", f"{max(w1['indep']):.2f}") == ("0.35", "0.57"))
check("PEFT linear c=1 worst excess shared", "0.16 to 0.25", f"{min(w1['shared']):.2f} to {max(w1['shared']):.2f}",
      (f"{min(w1['shared']):.2f}", f"{max(w1['shared']):.2f}") == ("0.16", "0.25"))
# registered as F1: per cohort, against the dense mean
dd = [PC[f"{b}|{c}|fw_linear"]["worst_by_scale"]["1"] - PC[f"{b}|{c}|dense_mean"]["worst_by_scale"]["1"]
      for b in B for c in ARMS["shared"]]
check("PEFT linear minus dense mean, per shared cohort, c=1", "0.02 to 0.11", f"{min(dd):.2f} to {max(dd):.2f}",
      (f"{min(dd):.2f}", f"{max(dd):.2f}") == ("0.02", "0.11"))
worse = {}
for r in ["fw_linear", "fw_dare_linear", "fw_magnitude_prune", "fw_ties", "fw_dare_ties"]:
    worse[r] = sum(t(r, b, "indep", "worst_excess") > t(r, b, "shared", "worst_excess") for b in B)
check("factor-wise rules worse on indep, bases out of 4", "linear, dare_linear, magprune 4; ties, dare_ties not", worse,
      worse["fw_linear"] == worse["fw_dare_linear"] == worse["fw_magnitude_prune"] == 4
      and worse["fw_ties"] < 4 and worse["fw_dare_ties"] < 4)
gaps = [t("fw_linear", b, "indep", "worst_excess") - t("fw_linear", b, "shared", "worst_excess") for b in B]
check("PEFT linear gap below 0.05 nats after selection, bases", "2", sum(g < 0.05 for g in gaps), sum(g < 0.05 for g in gaps) == 2)
d = [t("fw_linear", b, "indep", "gsm8k") - t("mean", b, "indep", "gsm8k") for b in B]
check("PEFT linear vs averaging, indep GSM8K (Section 6.5)", "within one point of averaging or better",
      " ".join(f"{x:+.3f}" for x in d), min(d) >= -0.01)
dt = {b: (t("fw_dare_ties", b, "shared", "gsm8k"), t("fw_dare_ties", b, "indep", "gsm8k")) for b in B}
check("PEFT dare_ties GSM8K shared / indep, Llama Qwen Yi (Section 6.5)",
      "0.055/0.674 0.587/0.795 0.095/0.747",
      " ".join(f"{dt[b][0]:.3f}/{dt[b][1]:.3f}" for b in ["llama31_8b", "qwen25_7b", "yi15_9b"]),
      [f"{dt[b][0]:.3f}/{dt[b][1]:.3f}" for b in ["llama31_8b", "qwen25_7b", "yi15_9b"]]
      == ["0.055/0.674", "0.587/0.795", "0.095/0.747"])
print("    PEFT dare_ties at w=1 (from the selected-scale table; see supplement Table S13):")
for b in B:
    print(f"      {b}: shared {t('fw_dare_ties', b, 'shared', 'gsm8k'):.3f}"
          f" indep {t('fw_dare_ties', b, 'indep', 'gsm8k'):.3f}"
          f" selected {T[f'fw_dare_ties|{b}|shared']['selected']} / {T[f'fw_dare_ties|{b}|indep']['selected']}")

# averaging against the best rule
worst = {"gsm8k": 0, "humaneval": 0}
for b in B:
    for a, cs in ARMS.items():
        for k in worst:
            avg = mean(PC[f"{b}|{c}|mean"]["acc_by_scale"]["1"][k]["accuracy"] for c in cs)
            best = max(t(r, b, a, k) for r in ALL_RULES)
            worst[k] = max(worst[k], best - avg)
check("averaging at 1/T behind the best rule, at most (points)", "3 GSM8K, 4.5 HumanEval",
      f"{100*worst['gsm8k']:.1f}, {100*worst['humaneval']:.1f}",
      100 * worst["gsm8k"] <= 3.0 and 100 * worst["humaneval"] <= 4.5)
w = t("wudi_pub", "llama31_8b", "indep", "gsm8k")
m = t("mean", "llama31_8b", "indep", "gsm8k")
m1 = mean(PC[f"llama31_8b|{c}|mean"]["acc_by_scale"]["1"]["gsm8k"]["accuracy"] for c in ARMS["indep"])
check("Llama indep: WUDI vs averaging (selected) vs averaging at 1/T", "0.697 / 0.596 / 0.791",
      f"{w:.3f} / {m:.3f} / {m1:.3f}", (r3(w), r3(m), r3(m1)) == ("0.697", "0.596", "0.791"))
print("    averaging selected scale on Llama:", T["mean|llama31_8b|shared"]["selected"], T["mean|llama31_8b|indep"]["selected"])

# cut runs (Section 7.4): every GSM8K run of the second evaluation
n = cut = low = 0
avg_max = 0.0
for k, row in PC.items():
    for sc, accs in row["acc_by_scale"].items():
        if "gsm8k" in accs:
            n += 1
            a = accs["gsm8k"]
            cut += a["cut_rate"] > 0.05
            low += a["cut_rate"] > 0.05 and a["accuracy"] <= 0.10
            if k.endswith("|mean"):
                avg_max = max(avg_max, a["cut_rate"])
refcut, ref_max = 0, 0.0
for k, v in REFS.items():  # own adapter per cohort, base model once per base
    for key in ["own_gsm8k", "base_gsm8k"]:
        if key in v:
            n += 1
            refcut += v[key]["cut_rate"] > 0.05
            ref_max = max(ref_max, v[key]["cut_rate"])
check("GSM8K runs cut on more than 5% of answers", "94 of 532, all merges",
      f"{cut + refcut} of {n}, {refcut} references", (cut + refcut, n, refcut) == (94, 532, 0))
check("of these, broken merges at accuracy <= 0.10 / the rest (registered S1)", "40 / 54",
      f"{low} / {cut - low}; S1 list {len(S['decisions']['S1']['over_5pct_cut'])}",
      (low, cut - low, len(S["decisions"]["S1"]["over_5pct_cut"])) == (40, 54, 54))
check("references cut at most / averaging cut at most", "1.4% / not above 5%",
      f"{100*ref_max:.1f}% / {100*avg_max:.1f}%", f"{100*ref_max:.1f}" == "1.4" and avg_max <= 0.05)


# --- the Magicoder adapter against its base (supplement Appendix F.6): results/phase3/weak_adapters.json
print("\n== the Magicoder adapter against its base (App. F.6)")
WK = json.loads((RES / "weak_adapters.json").read_text())
def he(b):
    o = WK[b]["own"]
    return ([o[c]["humaneval"]["accuracy"] for c in o], [o[c]["humaneval"]["mean_new_tokens"] for c in o],
            WK[b]["base"]["humaneval"])
for b, stated in [("llama31_8b", "0.622-0.652 vs 0.677"), ("qwen25_7b", "0.689-0.726 vs 0.756")]:
    a, _, bs = he(b)
    got = f"{min(a):.3f}-{max(a):.3f} vs {bs['accuracy']:.3f}"
    check(f"Magicoder adapter trails its base on all six {b} cohorts", stated, got,
          got == stated and max(a) < bs["accuracy"])
own_tok = [t for b in B for t in he(b)[1]]
base_tok = [he(b)[2]["mean_new_tokens"] for b in B]
check("Magicoder programs shorter than the base's on every base", "154-300 vs 311-408",
      f"{min(own_tok):.0f}-{max(own_tok):.0f} vs {min(base_tok):.0f}-{max(base_tok):.0f}",
      (round(min(own_tok)), round(max(own_tok)), round(min(base_tok)), round(max(base_tok))) == (154, 300, 311, 408)
      and max(own_tok) < min(base_tok))
a, _, bs = he("yi15_9b")
check("on Yi the Magicoder adapter beats its base", "beats", f"{min(a):.3f} > {bs['accuracy']:.3f}", min(a) > bs["accuracy"])

# --- prereg_rescale (Section 6.6, supplement Appendix H): results/phase3/rescale_summary.json
print("\n== the failing merges scaled down (prereg_rescale, run 2)")
RS = json.loads((RES / "rescale_summary.json").read_text())
RA, RD = RS["aggregate"], RS["decisions"]
check("reproduction gate at c = 1 (nats)", "0.00000", f"{RS['gate_max_diff_c1']:.5f}", RS["gate_max_diff_c1"] < 5e-6)
rr = lambda b, r: RA[f"{b}|{r}"]["shared"]["rescaled"] / RA[f"{b}|{r}"]["indep"]["rescaled"]
pub = [rr(b, "wudi_pub") for b in B]
check("published WUDI ratio at the selected scale", "3.6, 0.89, 0.72, 1.0",
      ", ".join(f"{x:.2f}" for x in pub),
      [f"{pub[0]:.1f}", f"{pub[1]:.2f}", f"{pub[2]:.2f}", f"{pub[3]:.1f}"] == ["3.6", "0.89", "0.72", "1.0"])
check("repaired on Mistral, Qwen and Yi: ratio 0.72 to 1.02", "0.72 to 1.02",
      f"{min(pub[1:]):.2f} to {max(pub[1:]):.2f}", (f"{min(pub[1:]):.2f}", f"{max(pub[1:]):.2f}") == ("0.72", "1.02"))
gap = [100 * (RA[f"{b}|wudi_pub"]["indep"]["gsm8k"] - RA[f"{b}|wudi_pub"]["shared"]["gsm8k"]) for b in B]
check("no GSM8K gap of published WUDI reaches 10 points", "< 10 on all four", ", ".join(f"{g:+.1f}" for g in gap),
      max(gap) < 10)
cf = [rr(b, "wudi_cf") for b in B]
check("closed form repaired on all four (ratios)", "0.95 to 1.32", f"{min(cf):.2f} to {max(cf):.2f}",
      (f"{min(cf):.2f}", f"{max(cf):.2f}") == ("0.95", "1.32"))
rm = {b: rr(b, "regmean_1e-6") for b in B}
check("adapter-only RegMean stays broken on Mistral and Qwen", "2.45 and 8.79",
      f"{rm['mistral_7b']:.2f} and {rm['qwen25_7b']:.2f}; Llama {rm['llama31_8b']:.2f}, Yi {rm['yi15_9b']:.2f}",
      (f"{rm['mistral_7b']:.2f}", f"{rm['qwen25_7b']:.2f}") == ("2.45", "8.79")
      and rm["llama31_8b"] < 2 and rm["yi15_9b"] < 2)
dt = [rr(b, "fw_dare_ties") for b in B]
check("dare_ties repaired on all four bases (ratio < 2)", "all < 2", ", ".join(f"{x:.2f}" for x in dt), max(dt) < 2)
sel_sh = sorted({c for v in RA.values() for c in v["shared"]["selected"]})
sel_in = sorted({c for v in RA.values() for c in v["indep"]["selected"]})
check("selected scales: shared 1/8 to 1/2, independent 1/2 or 1", "[0.125..0.5] / {0.5, 1}",
      f"{sel_sh} / {sel_in}", min(sel_sh) == 0.125 and max(sel_sh) == 0.5 and sel_in == [0.5, 1.0])
n = sum(sum(v["shared"]["selected"]) < sum(v["indep"]["selected"]) for v in RA.values())
check("smaller mean scale on shared cohorts (supplement)", "14 of 16", f"{n} of {len(RA)}", (n, len(RA)) == (14, 16))
# Figure S-rescale (Appendix H): where the mean excess over three cohorts is lowest and highest
RR, SC = RS["rows"], ["0.0625", "0.125", "0.25", "0.5", "1.0"]
RARM = {"shared": ["seed1", "seed2", "seed3"], "indep": ["indep1", "indep2", "indep3"]}
RRULES = ["wudi_pub", "wudi_cf", "regmean_1e-6", "fw_dare_ties"]
def curve_mean(b, r, arm):
    return [mean([RR[f"{b}|{c}|{r}"]["worst_by_scale"][s] for c in RARM[arm]]) for s in SC]
low, top = {}, {}
for arm in RARM:
    cs = [curve_mean(b, r, arm) for b in B for r in RRULES]
    low[arm] = sorted({SC[m.index(min(m))] for m in cs})
    top[arm] = sum(m[-1] == max(m) for m in cs)
check("shared: lowest mean excess at 1/8 to 1/2 in all 16 pairs", "['0.125', '0.25', '0.5']", str(low["shared"]),
      set(low["shared"]) <= {"0.125", "0.25", "0.5"})
check("shared: c = 1 the worst of five scales", "11 of 16", f"{top['shared']} of 16", top["shared"] == 11)
check("independent: lowest at 1/2 or 1; c = 1 worst in one pair", "{0.5, 1.0}; 1",
      f"{low['indep']}; {top['indep']}", set(low["indep"]) <= {"0.5", "1.0"} and top["indep"] == 1)
check("registered decisions", "R1-R3 fail, R4-R5 hold",
      " ".join(f"{k}:{'holds' if v['holds'] else 'fails'}" for k, v in RD.items()),
      [RD[k]["holds"] for k in ("R1", "R2", "R3", "R4", "R5")] == [False, False, False, True, True])

print("\nall checks pass" if bad == 0 else f"\n{bad} check(s) FAIL")
