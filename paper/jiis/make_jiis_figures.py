#!/usr/bin/env python3
"""Figures of the JIIS version that are drawn from the corrected evaluation
(results/phase3/twosided_percohort.json, notes/twosided_results_2026-12-06.md):

  fig0_concept_jiis.pdf  Figure 1, with panel (d) from the corrected evaluation
  fig_wudi_jiis.pdf      WUDI as published (no rank truncation) and the plain sum
                         it starts from, shared against independent cohorts
  fig_rules_jiis.pdf     every rule of the corrected evaluation on every base,
                         accuracy on shared against independent cohorts

Every number is read from the result file. Style, palette and helpers come from
paper/nc/make_figures.py; output goes to paper/nc/figures/ beside the others.

    python paper/jiis/make_jiis_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nc"))

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

from make_figures import (  # noqa: E402
    AQUA, BASES, BL, BLUE, FAINT, GRID, INK2, ORANGE, RES, WIDE, lab, save, title,
)
import make_concept_figures as mc  # noqa: E402

PC = json.loads((RES / "twosided_percohort.json").read_text())["rows"]
ARMS = {"shared": ["seed1", "seed2", "seed3"], "indep": ["indep1", "indep2", "indep3"]}


def acc(base, cohort, rule, bench, scale=None):
    x = PC[f"{base}|{cohort}|{rule}"]
    k = str(scale or x["selected"])
    return x["acc_by_scale"][k][bench]["accuracy"]


def per_cohort(base, arm, rule, bench, scale=None):
    return [acc(base, c, rule, bench, scale) for c in ARMS[arm]]


def fig_concept_jiis():
    b = "llama31_8b"
    over = {a2: (np.mean(per_cohort(b, a, "mean", "gsm8k", 1)),
                 np.mean(per_cohort(b, a, "dense_wudi_pub", "gsm8k")))
            for a, a2 in (("shared", "sh"), ("indep", "in"))}
    mc.fig_concept(acc_override=over, name="fig0_concept_jiis")


def fig_wudi_jiis():
    rules = [("dense_wudi_pub", "WUDI as published"), ("dense_sum", "plain sum")]
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.9), sharey=True)
    ys, labels = [], []
    y = 0.0
    pos = {}
    for b in BASES[::-1]:
        for r, name in rules[::-1]:
            pos[b, r] = y
            ys.append(y)
            labels.append(f"{BL[b]}, {name}")
            y += 1.0
        y += 0.5
    for ax, bench, nm in zip(axes, ("gsm8k", "humaneval"), ("GSM8K", "HumanEval")):
        first = True
        for b in BASES:
            avg1 = np.mean(per_cohort(b, "shared", "mean", bench, 1)
                           + per_cohort(b, "indep", "mean", bench, 1))
            for r, _ in rules:
                yy = pos[b, r]
                sh, ind = per_cohort(b, "shared", r, bench), per_cohort(b, "indep", r, bench)
                ms, mi = np.mean(sh), np.mean(ind)
                ax.plot([ms, mi], [yy, yy], color=FAINT, lw=2.4, zorder=1,
                        solid_capstyle="round")
                ax.scatter(ind, [yy + 0.16] * 3, s=6, color=BLUE, alpha=0.45, lw=0, zorder=2)
                ax.scatter(sh, [yy - 0.16] * 3, s=6, color=ORANGE, alpha=0.45, lw=0, zorder=2)
                ax.scatter([mi], [yy], s=28, color=BLUE, marker="o", zorder=3,
                           label="a different seed per task" if first else None)
                ax.scatter([ms], [yy], s=32, color=ORANGE, marker="^", zorder=3,
                           label="one seed for all tasks" if first else None)
                ax.scatter([avg1], [yy], s=24, facecolor="none", edgecolor=INK2,
                           marker="D", lw=0.8, zorder=3,
                           label="averaging, same adapters" if first else None)
                first = False
        ax.set_xlim(-0.02, 0.9)
        ax.set_ylim(-0.6, y - 0.9)
        ax.set_yticks(ys)
        ax.set_yticklabels(labels, fontsize=6.3)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(f"{nm} accuracy")
        title(ax, nm)
    lab(axes[0], "a", x=-0.02)
    lab(axes[1], "b")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.6, 1.04),
               fontsize=6.8, handletextpad=0.3, columnspacing=1.4)
    fig.subplots_adjust(left=0.27, right=0.98, top=0.86, bottom=0.14, wspace=0.08)
    save(fig, "fig_wudi_jiis")
    for b in BASES:
        for r, _ in rules:
            print(f"  {b:11s} {r:15s} GSM8K {np.mean(per_cohort(b, 'shared', r, 'gsm8k')):.3f}/"
                  f"{np.mean(per_cohort(b, 'indep', r, 'gsm8k')):.3f}  HumanEval "
                  f"{np.mean(per_cohort(b, 'shared', r, 'humaneval')):.3f}/"
                  f"{np.mean(per_cohort(b, 'indep', r, 'humaneval')):.3f}")


FAMILIES = [
    ("averaging and sparsifying", INK2, "o",
     ["mean", "ties", "dare", "dare_ties", "magprune", "knots_ties", "tvq_b2", "dense_mean", "dense_sum"]),
    ("solvers built from the adapters", "#8e44ad", "v",
     ["wudi_pub", "dense_wudi_pub", "wudi_cf", "dense_wudi_cf", "regmean_1e-6", "regmean_0.01"]),
    ("factors merged separately (PEFT)", AQUA, "s",
     ["fw_linear", "fw_ties", "fw_dare_linear", "fw_dare_ties", "fw_magnitude_prune"]),
]


def fig_rules_jiis():
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.75))
    for ax, bench, nm in zip(axes, ("gsm8k", "humaneval"), ("GSM8K", "HumanEval")):
        ax.plot([0, 0.9], [0, 0.9], color=INK2, lw=0.7, zorder=1)
        ax.fill_between([0, 0.9], [-0.05, 0.85], [0.05, 0.95], color=GRID, alpha=0.6, lw=0, zorder=0)
        for fam, col, mk, rules in FAMILIES:
            xs, ys = [], []
            for b in BASES:
                for r in rules:
                    xs.append(np.mean(per_cohort(b, "indep", r, bench)))
                    ys.append(np.mean(per_cohort(b, "shared", r, bench)))
            ax.scatter(xs, ys, s=17, color=col, marker=mk, alpha=0.85, lw=0, zorder=3,
                       label=fam if bench == "gsm8k" else None)
        ax.set_xlim(-0.02, 0.9)
        ax.set_ylim(-0.02, 0.9)
        ax.set_aspect("equal")
        ax.set_xlabel("accuracy, a different seed per task")
        ax.set_ylabel("accuracy, one seed for all tasks")
        ax.text(0.01, 0.88, "grey band: within 5 points\n"
                "below it: worse when the\nadapters share a seed",
                ha="left", va="top", fontsize=6.3, color=INK2)
        # the two outliers the text discusses, located from the data
        x = np.mean(per_cohort("llama31_8b", "indep", "ties", bench))
        y = np.mean(per_cohort("llama31_8b", "shared", "ties", bench))
        ax.annotate("TIES, Llama\n(scale chosen\ndifferently)", (x, y), xytext=(0.30, 0.56),
                    fontsize=6.0, color=INK2, ha="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
        x = np.mean(per_cohort("yi15_9b", "indep", "fw_dare_ties", bench))
        y = np.mean(per_cohort("yi15_9b", "shared", "fw_dare_ties", bench))
        ax.annotate("PEFT dare_ties", (x, y), xytext=(0.46, 0.17) if bench == "gsm8k" else (0.22, 0.13),
                    fontsize=6.0, color=INK2, ha="center",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
        title(ax, nm)
    lab(axes[0], "a")
    lab(axes[1], "b")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.02),
               fontsize=6.8, handletextpad=0.2, columnspacing=1.2, markerscale=1.3)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.86, bottom=0.14, wspace=0.22)
    save(fig, "fig_rules_jiis")
    for fam, _, _, rules in FAMILIES:
        for bench in ("gsm8k", "humaneval"):
            d = [np.mean(per_cohort(b, "shared", r, bench)) - np.mean(per_cohort(b, "indep", r, bench))
                 for b in BASES for r in rules]
            print(f"  {fam:34s} {bench:9s} n={len(d):2d} shared-indep min {min(d):+.3f} max {max(d):+.3f}"
                  f" within 0.05: {sum(abs(x) <= 0.05 for x in d)}")


if __name__ == "__main__":
    fig_concept_jiis()
    fig_wudi_jiis()
    fig_rules_jiis()
