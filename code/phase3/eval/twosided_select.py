"""Excess NLL and scale selection, shared by the runner and the analyzer so the
two cannot disagree. Halves and the overlap rule: notes/prereg_twosided_2026-12-02.md."""
from __future__ import annotations

TEST = range(0, 500)         # reported
SELECT = range(500, 1000)    # chooses the scale only
SCALES = (1, 2, 4)


def mean_nll(per_example, overlap, idx):
    s = n = 0
    for i in idx:
        if i < len(per_example) and not overlap[i]:
            s += per_example[i]["nll_sum"]
            n += per_example[i]["n"]
    return s / n if n else float("nan")


def excess(per_task, own, overlap, idx):
    """{task: NLL(merged) - NLL(own adapter)} on the examples idx."""
    return {t: mean_nll(per_task[t], overlap[t], idx) - mean_nll(own[t], overlap[t], idx)
            for t in per_task}


def worst(ex):
    v = list(ex.values())
    return float("inf") if any(x != x for x in v) else max(v)


def select_scale(by_scale, own, overlap):
    """Smallest worst-task excess on the selection half; ties to the smaller c."""
    w = {c: worst(excess(by_scale[c], own, overlap, SELECT)) for c in sorted(by_scale)}
    return min(sorted(w), key=lambda c: w[c]), w
