#!/usr/bin/env python3
"""Figure S-rescale of the JIIS supplement (Appendix H): the worst-task excess
of each failing merge at every merge scale c, on shared and independent
cohorts. Read from results/phase3/rescale_summary.json, which
code/phase3/scripts/analyze_rescale.py wrote (prereg_rescale, run 2); the
values are the excess on the reporting half (examples 0-499), the same numbers
Table S17 summarises. The scale itself was chosen on examples 500-999.

    python -I paper/jiis/make_rescale_figure.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "nc"))

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from make_figures import BASES, BL, BLUE, GRID, INK2, ORANGE, RES, WIDE, save, title  # noqa: E402

S = json.loads((RES / "rescale_summary.json").read_text(encoding="utf-8"))
assert S["gate_max_diff_c1"] < 0.01, "the reproduction gate did not pass"
ROWS = S["rows"]
ARMS = {"shared": ["seed1", "seed2", "seed3"], "indep": ["indep1", "indep2", "indep3"]}
RULES = [("wudi_pub", "WUDI, published"), ("wudi_cf", "WUDI, closed form"),
         ("regmean_1e-6", "RegMean (adapters)"), ("fw_dare_ties", "dare_ties")]
SCALES = [0.0625, 0.125, 0.25, 0.5, 1.0]
TICKS = ["1/16", "1/8", "1/4", "1/2", "1"]
STYLE = {"shared": (ORANGE, "^", "-", "shared A"), "indep": (BLUE, "o", "--", "independent A")}


def curve(base, arm, rule):
    m = np.array([[ROWS[f"{base}|{c}|{rule}"]["worst_by_scale"][str(s)] for s in SCALES]
                  for c in ARMS[arm]])
    return m


def main():
    fig, axes = plt.subplots(len(RULES), len(BASES), figsize=(WIDE, 6.2), sharex=True)
    x = np.arange(len(SCALES))
    for i, (rule, rname) in enumerate(RULES):
        for j, base in enumerate(BASES):
            ax = axes[i, j]
            for arm in ("indep", "shared"):
                col, mk, ls, name = STYLE[arm]
                m = curve(base, arm, rule)
                for row in m:
                    ax.plot(x, row, color=col, lw=0.5, alpha=0.35, ls=ls)
                ax.plot(x, m.mean(0), color=col, lw=1.3, ls=ls, marker=mk, ms=3.2,
                        label=name if (i, j) == (0, 0) else None)
                # the scale each cohort selected on the held-out half
                for c in ARMS[arm]:
                    r = ROWS[f"{base}|{c}|{rule}"]
                    k = SCALES.index(float(r["selected"]))
                    ax.scatter([k], [r["worst_by_scale"][str(SCALES[k])]], s=14,
                               facecolor="none", edgecolor=col, lw=0.7, zorder=4)
            ax.set_yscale("log")
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(x)
            ax.set_xticklabels(TICKS, fontsize=6.2)
            ax.tick_params(axis="y", labelsize=6.2)
            ax.grid(True, color=GRID, lw=0.4, which="major")
            if i == 0:
                title(ax, BL[base])
            if j == 0:
                ax.set_ylabel(f"{rname}\nworst-task excess (nats)", fontsize=6.6)
            if i == len(RULES) - 1:
                ax.set_xlabel("merge scale c", fontsize=6.6)
    axes[0, 0].scatter([], [], s=14, facecolor="none", edgecolor=INK2, lw=0.7,
                       label="scale chosen on held-out data")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               frameon=False, fontsize=6.8, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.965), h_pad=0.6, w_pad=0.5)
    save(fig, "fig_rescale")


if __name__ == "__main__":
    main()
