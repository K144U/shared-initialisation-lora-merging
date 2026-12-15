"""N_perm: the heuristics' lean (app_merging.tex lines 84-92), recomputed
independently from results/phase3/heur_tost_summary.json.

Claims: 29 of the 38 non-zero differences favour shared cohorts (of 40);
sign test p = 0.0017; a permutation test that relabels whole cohorts within
each base gives p = 0.007 for a mean lean of 0.7 points; all four bases lean
the same way.
Own implementation (not the project's heuristics_cohort_permutation.py):
exact enumeration of the C(6,3)^4 = 160,000 joint relabelings.
"""
import json
import sys
from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from _cohort import Tee  # noqa: E402

import numpy as np  # noqa: E402

out = Tee(HERE / "N_perm.out.txt")
eq = json.loads((ROOT / "results/phase3/heur_tost_summary.json").read_text())["equivalence"]
bases = sorted(next(iter(eq.values()))["per_base"])
cells = list(eq)
acc = {b: np.array([eq[c]["per_base"][b]["shared"] + eq[c]["per_base"][b]["indep"] for c in cells])
       for b in bases}                                    # rows: cells; cols: 3 shared then 3 indep

# per-cell differences d = mean(indep) - mean(shared); negative = lean toward shared
d = np.concatenate([acc[b][:, 3:].mean(1) - acc[b][:, :3].mean(1) for b in bases])
d_round = np.round(d, 12)
nz = d_round[d_round != 0]
k_shared = int((nz < 0).sum())
out(f"cells {d.size}; non-zero {nz.size}; favour shared {k_shared}")
p_sign = 2 * Fraction(sum(comb(nz.size, k) for k in range(k_shared, nz.size + 1)), 2 ** nz.size)
out(f"sign test two-sided p = {float(p_sign):.5f}")

# cohort-level exact permutation
splits = list(combinations(range(6), 3))


def base_stat(b, s):
    other = [c for c in range(6) if c not in s]
    return float((acc[b][:, other].mean(1) - acc[b][:, list(s)].mean(1)).mean())


per_base = {b: np.array([base_stat(b, s) for s in splits]) for b in bases}
obs_b = {b: base_stat(b, (0, 1, 2)) for b in bases}
obs = float(np.mean(list(obs_b.values())))
null = np.array([np.mean(x) for x in product(*per_base.values())])
p_two = float(np.mean(np.abs(null) >= abs(obs) - 1e-12))
out(f"relabelings {null.size}; mean lean {100*obs:.3f} points; two-sided p = {p_two:.5f}")
out(f"per-base mean d (points): {{{', '.join(f'{b}: {100*v:.2f}' for b, v in obs_b.items())}}}")

ok = (d.size == 40 and nz.size == 38 and k_shared == 29 and round(float(p_sign), 4) == 0.0017
      and round(p_two, 3) == 0.007 and round(100 * abs(obs), 1) == 0.7 and all(v < 0 for v in obs_b.values()))
out("all stated values reproduced:", ok)
assert ok
out.save()
