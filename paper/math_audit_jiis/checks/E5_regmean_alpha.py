"""E5: RegMean's shipped regulariser and the size of the ridge (app_moved.tex
lines 61-91; s6_merging.tex lines 211-216; s7_discussion.tex lines 25-27).

S1  alpha G + (1 - alpha) diag(G) = alpha (G + (1 - alpha)/alpha diag(G)), and the
    RegMean solve is unchanged by a common positive factor               [exact]
S2  Which Gram does the ridge lambda act on?
      merge (code/phase3/merging/regmean.py): denom = sum_t w_t g_t + lambda I with
        w_t = 1/T (every config), i.e. lambda acts on the MEAN Gram (1/T) sum A_t^T A_t;
      ridge-size analysis (code/phase3/scripts/regmean_published_default.py):
        G = sum_t A_t^T A_t, the SUM.
    For PEFT's initialisation (Var = 1/(3d)) the equivalent ridge
    (1-alpha)/alpha * mean diag is computed under both conventions and compared
    with the paper's 5.8e-4 to 6.8e-4; kappa(G + 0.01 I) likewise against
    the paper's "about 1.5e2".
"""
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from _cohort import Tee  # noqa: E402

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

out = Tee(HERE / "E5_regmean_alpha.out.txt")
rng = np.random.default_rng(9)

# S1 exact (fixed sizes with symbolic entries; the identity is entrywise)
a = sp.symbols("alpha", positive=True)
G = sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"g{min(i, j)}{max(i, j)}"))
Dg = sp.diag(*[G[i, i] for i in range(3)])
lhs = a * G + (1 - a) * Dg
rhs = a * (G + (1 - a) / a * Dg)
out("S1 alpha G + (1-alpha) diag G - alpha (G + (1-alpha)/alpha diag G) =", sp.simplify(lhs - rhs))
d, T = 6, 3
Ws = [rng.standard_normal((4, d)) for _ in range(T)]
Gs = [(lambda A: A.T @ A + 0.1 * np.eye(d))(rng.standard_normal((d, d))) for _ in range(T)]
sol = lambda c: sum(W @ (c * Gt) for W, Gt in zip(Ws, Gs)) @ np.linalg.inv(sum(c * Gt for Gt in Gs))
out(f"S1 RegMean solve with all Grams scaled by 0.9 vs unscaled: max diff {np.abs(sol(0.9) - sol(1.0)).max():.1e}")

# S2 evidence from the code
rm = (ROOT / "code/phase3/merging/regmean.py").read_text(encoding="utf-8")
an = (ROOT / "code/phase3/scripts/regmean_published_default.py").read_text(encoding="utf-8")
ev = (ROOT / "code/phase3/eval/run_eval_cell.py").read_text(encoding="utf-8")
out("S2 code, merge:   ", [l.strip() for l in rm.splitlines()
                           if re.search(r"denom = denom \+ w \* g|denom = denom \+ ridge|w = float\(weights", l)])
out("S2 code, default weights in run_eval_cell.py:",
    [l.strip() for l in ev.splitlines() if 'cfg.get("weights"' in l])
out("S2 code, analysis:", [l.strip() for l in an.splitlines() if re.search(r"G = sum\(A\.T @ A", l)])
cfgs = list((ROOT / "code/phase3/configs").rglob("*.yaml"))
wvals = set()
for f in cfgs:
    txt = f.read_text(encoding="utf-8", errors="replace")
    if "method: regmean" in txt:
        m = re.search(r"^weights:\s*\n((?:- .*\n)+)", txt, re.M)
        wvals.add(tuple(float(x) for x in re.findall(r"- ([0-9.]+)", m.group(1))) if m else "default 1/T")
out(f"S2 configs with method regmean: {sum('method: regmean' in f.read_text(encoding='utf-8', errors='replace') for f in cfgs)}; "
    f"weights seen: {sorted(map(str, wvals))}")

alpha, r, Tn = 0.9, 16, 4
for d in (4096, 3584):
    var = 1.0 / (3 * d)                         # kaiming_uniform_(a=sqrt 5) on a d-wide A
    md_sum, md_mean = Tn * r * var, r * var
    out(f"S2 d={d}: (1-a)/a * mean diag, SUM Gram = {(1-alpha)/alpha*md_sum:.3e}; "
        f"MEAN Gram (what the merge's lambda acts on) = {(1-alpha)/alpha*md_mean:.3e}")

# kappa(G + lambda I) under the two conventions on a synthetic collapsed and separated cohort
d = 4096
A0 = rng.uniform(-1, 1, (r, d)) / np.sqrt(d)
coh = {"shared": [A0 + 0.13 * np.linalg.norm(A0) * E / np.linalg.norm(E)
                  for E in [rng.standard_normal((r, d)) for _ in range(Tn)]],
       "independent": [rng.uniform(-1, 1, (r, d)) / np.sqrt(d) for _ in range(Tn)]}
for name, As in coh.items():
    S = np.vstack(As)                                   # (Tr x d); G_sum = S^T S has rank Tr < d
    lmax_sum = np.linalg.eigvalsh(S @ S.T).max()
    for lam in (6e-4, 0.01):
        k_sum = (lmax_sum + lam) / lam                  # smallest eigenvalue of G_sum + lam I is lam
        k_mean = (lmax_sum / Tn + lam) / lam
        out(f"S2 {name:11s} lambda={lam:g}: kappa(G_sum + lambda I) = {k_sum:.3g}; "
            f"kappa(G_mean + lambda I) = {k_mean:.3g}")
out.save()
