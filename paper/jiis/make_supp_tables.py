#!/usr/bin/env python3
"""Tables of the second evaluation for the JIIS supplement, written to
paper/jiis/app_second_eval_tables.tex. Every number is read from
results/phase3/twosided_summary.json (the registered analysis) and
results/phase3/twosided_percohort.json (the same data, cohorts kept apart).

    python paper/jiis/make_supp_tables.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE.parent.parent / "results" / "phase3"
S = json.loads((RES / "twosided_summary.json").read_text())
PC = json.loads((RES / "twosided_percohort.json").read_text())
T, DEC, REFS = S["table"], S["decisions"], S["refs"]
BASES = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
BL = {"llama31_8b": "Llama", "mistral_7b": "Mistral", "qwen25_7b": "Qwen", "yi15_9b": "Yi"}
ARMS = {"shared": ["seed1", "seed2", "seed3"], "indep": ["indep1", "indep2", "indep3"]}
RULES = [
    ("mean", "averaging (task arithmetic)"), ("ties", "TIES"), ("dare", "DARE"),
    ("dare_ties", "DARE+TIES"), ("magprune", "magnitude pruning"),
    ("knots_ties", "KnOTS-TIES"), ("tvq_b2", "TVQ, 2 bits"),
    ("dense_mean", "dense mean"), ("dense_sum", "dense sum"),
    ("wudi_pub", "WUDI, published"), ("dense_wudi_pub", "dense WUDI, published"),
    ("wudi_cf", "WUDI, closed form"), ("dense_wudi_cf", "dense WUDI, closed form"),
    ("regmean_1e-6", r"RegMean, adapter, $\lambda{=}10^{-6}$"),
    ("regmean_0.01", r"RegMean, adapter, $\lambda{=}0.01$"),
    ("fw_linear", r"PEFT \texttt{linear}"), ("fw_ties", r"PEFT \texttt{ties}"),
    ("fw_dare_linear", r"PEFT \texttt{dare\_linear}"),
    ("fw_dare_ties", r"PEFT \texttt{dare\_ties}"),
    ("fw_magnitude_prune", r"PEFT \texttt{magnitude\_prune}"),
]


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def acc_table(bench, name, label):
    out = [r"\begin{table}[tbp]", r"\centering", r"\scriptsize",
           rf"\caption{{{name} accuracy in the second evaluation, mean over three "
           r"shared / three independent cohorts, at the scale each rule selected on "
           r"held-out examples. Reference rows: the base model and the task's own "
           r"adapter.}",
           rf"\label{{{label}}}", r"\setlength{\tabcolsep}{3pt}",
           r"\begin{tabular}{l" + "c" * 8 + "}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{BL[b]}}}" for b in BASES) + r" \\",
           " & " + " & ".join("sh. & ind." for _ in BASES) + r" \\", r"\midrule"]
    base = [f"{REFS[f'{b}|seed1'][f'base_{bench}']['accuracy']:.3f}" for b in BASES]
    out.append("base model & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{x}}}" for x in base) + r" \\")
    own = []
    for b in BASES:
        for a, cs in ARMS.items():
            own.append(f"{mean(REFS[f'{b}|{c}'][f'own_{bench}']['accuracy'] for c in cs):.3f}")
    out.append("own adapter & " + " & ".join(own) + r" \\")
    out.append(r"\midrule")
    for r, nm in RULES:
        cells = []
        for b in BASES:
            for a in ARMS:
                cells.append(f"{T[f'{r}|{b}|{a}'][bench]:.3f}")
        out.append(f"{nm} & " + " & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(out)


def nll_table():
    out = [r"\begin{table}[tbp]", r"\centering", r"\scriptsize",
           r"\caption{Worst-task NLL excess (nats) in the second evaluation, on the "
           r"reporting half (examples 0 to 499), mean over three shared / three independent cohorts, at "
           r"the selected scale; the last column gives the scales selected "
           r"(Llama, Mistral, Qwen, Yi; shared cohorts first).}",
           r"\label{tab:second-nll}", r"\setlength{\tabcolsep}{2.5pt}",
           r"\begin{tabular}{l" + "c" * 8 + "l}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{BL[b]}}}" for b in BASES) + r" & scale \\",
           " & " + " & ".join("sh. & ind." for _ in BASES) + r" & \\", r"\midrule"]
    for r, nm in RULES:
        cells = [f"{T[f'{r}|{b}|{a}']['worst_excess']:.3f}" for b in BASES for a in ARMS]
        sel = "".join(
            "".join(str(s) for s in T[f"{r}|{b}|shared"]["selected"]) + "/"
            + "".join(str(s) for s in T[f"{r}|{b}|indep"]["selected"]) + " " for b in BASES)
        out.append(f"{nm} & " + " & ".join(cells) + rf" & \texttt{{{sel.strip()}}} \\")
    out += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(out)


def decisions_table():
    text = {
        "F1": "PEFT \\texttt{linear} at $c=1$ equals the dense mean on shared cohorts "
              "(within 0.02 nats in 11 of 12)",
        "F2": "PEFT \\texttt{linear} is worse on independent cohorts by $\\ge 0.05$ nats "
              "on 3 of 4 bases, with less than half that gap for the product mean",
        "F3": "at least 4 of the 5 PEFT rules are worse on independent cohorts on 3 of 4 bases",
        "F4": "on independent cohorts PEFT \\texttt{linear} is $\\ge 5$ GSM8K points below "
              "averaging on 3 of 4 bases, and within 3 on shared cohorts",
        "W1": "dense published WUDI is $\\ge 10$ GSM8K points lower on shared cohorts "
              "on 3 of 4 bases",
        "W2": "the dense plain sum differs by less than 10 points on 3 of 4 bases",
        "S1": "with 1024 tokens at most 5\\% of answers are cut in every run above 0.10",
        "S2": "on independent cohorts rank-16 WUDI never beats averaging by more than 3 points",
    }
    out = [r"\begin{table}[tbp]", r"\centering", r"\small",
           r"\caption{The predictions registered for the second evaluation and their "
           r"outcome, as the analysis script decided them.}",
           r"\label{tab:second-decisions}",
           r"\begin{tabularx}{\textwidth}{l>{\raggedright\arraybackslash}Xl}", r"\toprule",
           r"& prediction & outcome \\", r"\midrule"]
    for k, v in DEC.items():
        out.append(f"{k} & {text[k]} & {'holds' if v['holds'] else 'fails'} \\\\")
    out += [r"\bottomrule", r"\end{tabularx}", r"\end{table}", ""]
    return "\n".join(out)


def main():
    body = ["% Generated by paper/jiis/make_supp_tables.py; do not edit by hand.",
            decisions_table(), nll_table(),
            acc_table("gsm8k", "GSM8K", "tab:second-gsm8k"),
            acc_table("humaneval", "HumanEval", "tab:second-humaneval")]
    p = HERE / "app_second_eval_tables.tex"
    p.write_text("\n".join(body), encoding="utf-8")
    print("wrote", p)


if __name__ == "__main__":
    main()
