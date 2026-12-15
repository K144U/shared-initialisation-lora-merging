"""E1: the tilt (s4_theory.tex eq:tilt, lines 9-22; app_theory.tex line 3).

S1  A_t^T = (W0 + X_t)(W0^T A_t^T), so V_t = col(W0 + X_t)   [exact, all sizes]
S2  W0^T X_t = 0                                              [exact, all sizes]
S3  Gram of W0 + X_t is I + X_t^T X_t                         [exact, all sizes]
S4  tan(theta_i) = sigma_i(X_t) for the principal angles between V_t and col(W0)
S5  ||X_t||_2 <= ||E_t||_2 / (sigma_min(A0) - ||E_t||_2) when ||E_t||_2 < sigma_min(A0)
    (the paper writes ||X_t|| <~ ||E_t|| / sigma_min(A0))
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cohort import SKILL, Tee, orth  # noqa: E402
sys.path.insert(0, SKILL)

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from falsify import Mat, search  # noqa: E402
from nc_rewrite import rewrite  # noqa: E402

out = Tee(HERE / "E1_tilt.out.txt")

# ---------------------------------------------------------------- exact parts
# W = W0, Wt = W0^T, At = A_t^T, A = A_t, Gi = (W0^T A_t^T)^{-1}, Git = its transpose.
W, Wt, At, A, Gi, Git = sp.symbols("W Wt At A Gi Git", commutative=False)
rules = [([Wt, W], []),            # W0^T W0 = I   (orthonormal basis)
         ([Gi, Wt, At], []),       # G^{-1} G = I  with G = W0^T A_t^T
         ([A, W, Git], [])]        # G^T G^{-T} = I with G^T = A_t W0
Pp = 1 - W * Wt
X = Pp * At * Gi                   # the tilt
Xt = Git * A * Pp                  # its transpose (P_perp is symmetric)

s1 = rewrite((W + X) * (Wt * At) - At, rules)
s2 = rewrite(Wt * X, rules)
s3 = rewrite((Wt + Xt) * (W + X) - (1 + Xt * X), rules)
out("S1 (W0 + X)(W0^T A^T) - A^T  ->", s1)
out("S2 W0^T X                    ->", s2)
out("S3 (W0+X)^T(W0+X) - (I+X^T X)->", s3)
assert s1 == 0 and s2 == 0 and s3 == 0

# ---------------------------------------------------------------- numeric parts
def setup(Z, Q, r):
    """W0 = first r columns of an orthogonal Q; X = P_perp Z."""
    W0 = Q[:, :r]
    Xt_ = (np.eye(Q.shape[0]) - W0 @ W0.T) @ Z
    return W0, Xt_


def s4_claim(Z, Q):
    r = Z.shape[1]
    W0, X_ = setup(Z, Q, r)
    V = orth(W0 + X_)
    # cosines from W0^T V, sines from P_perp V (stable at small angles); the
    # i-th largest cosine pairs with the i-th smallest sine
    cos = np.sort(np.linalg.svd(W0.T @ V, compute_uv=False))[::-1]
    sin = np.sort(np.linalg.svd((np.eye(Q.shape[0]) - W0 @ W0.T) @ V, compute_uv=False))
    sig = np.sort(np.linalg.svd(X_, compute_uv=False))
    if sig.max() > 1e3 or cos.min() < 1e-6:   # angles within 0.06 degrees of 90
        return None
    return np.sort(sin / cos), sig


for d, r in [(2, 1), (3, 1), (4, 2), (6, 3), (9, 4)]:
    res = search(s4_claim, kind="eq", Z=Mat(d, r), Q=Mat(d, d, kind="orth"),
                 seed=0, rtol=1e-6, atol=1e-8, time_limit=20, name=f"E1.S4 d={d} r={r}")
    out(res.report())
    res.save(str(HERE / f"E1_S4_{d}x{r}.json"))


def s5_claim(A0, E):
    s_min = np.linalg.svd(A0, compute_uv=False).min()
    nE = np.linalg.norm(E, 2)
    if nE >= 0.95 * s_min or s_min < 1e-6 * np.linalg.norm(A0, 2):
        return None
    W0 = orth(A0.T)
    Pp_ = np.eye(A0.shape[1]) - W0 @ W0.T
    At_ = (A0 + E).T
    X_ = Pp_ @ At_ @ np.linalg.inv(W0.T @ At_)
    return np.linalg.norm(X_, 2), nE / (s_min - nE)


for r, d in [(1, 2), (1, 4), (2, 3), (2, 6), (3, 8)]:
    res = search(s5_claim, kind="le", A0=Mat(r, d), E=Mat(r, d), seed=0, atol=1e-7,
                 time_limit=20, name=f"E1.S5 r={r} d={d}")
    out(res.report())
    res.save(str(HERE / f"E1_S5_{r}x{d}.json"))

out.save()
