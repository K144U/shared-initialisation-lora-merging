"""E2: facts stated in s2_background.tex, s3_collapse.tex and s5_prevalence.tex.

S1  tauH = Dbar Hbar^+ minimises sum_t ||w P_t - D_t||^2 (always), and is the
    minimum-norm exact interpolator when one exists (s2 lines 82-84)
S2  coincident subspaces: Hbar = P and tauH = Dbar (s2 lines 91-93)
S3  mutually orthogonal subspaces: every nonzero eigenvalue of Hbar is 1/T and the
    amplification equals T (s3 lines 135-136, s4 line 64)
S4  identical subspaces: the stacked bases [V_1 ... V_T] have r singular values
    sqrt(T) and (T-1) r zeros (s3 lines 145-147)
S5  A_t -> Q A_t, B_t -> B_t Q^{-1} keeps B_t A_t, the row space, the cosines and
    Hbar (s5 lines 44-46)
S6  ...but "no edit of the A factors that keeps each adapter's behaviour can
    repair a cohort" needs rank(B_t) = r: exact counterexample with rank-deficient B
S7  relative distance between independent draws of A is sqrt(2) (s5 line 87),
    with the project's definition ||A_i - A_1||_F / ||A_1||_F
S8  audit cost O(T^2 r^2 d) per layer (s5 line 7): operation count
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cohort import Tee, exact, orth, proj  # noqa: E402

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

out = Tee(HERE / "E2_background.out.txt")
rng = np.random.default_rng(3)

# S1: least-squares characterisation, including inconsistent (overlapping) cases
worst_grad, worst_opt = 0.0, 0.0
for d, r, T, m in [(6, 2, 3, 4), (10, 3, 4, 5), (8, 4, 4, 3), (20, 4, 4, 6)]:
    for overlap in (False, True):
        As = [rng.standard_normal((r, d)) for _ in range(T)]
        if overlap:                    # make two subspaces share directions: Tr > d or equal rows
            As[1][: r // 2] = As[0][: r // 2]
        Ds = [rng.standard_normal((m, r)) @ A for A in As]
        ex = exact(As, Ds)
        tau = ex["tau"]
        Ps = [proj(A.T) for A in As]
        f = lambda w: sum(np.linalg.norm(w @ P - D) ** 2 for P, D in zip(Ps, Ds))
        grad = 2 * sum((tau @ P - D) @ P for P, D in zip(Ps, Ds))
        worst_grad = max(worst_grad, np.linalg.norm(grad) / np.linalg.norm(sum(Ds)))
        f0 = f(tau)
        for _ in range(50):
            Z = rng.standard_normal(tau.shape) * 1e-3 * np.linalg.norm(tau)
            worst_opt = max(worst_opt, (f0 - f(tau + Z)) / max(f0, 1e-300))
out(f"S1 relative gradient of sum ||w P_t - D_t||^2 at tauH: {worst_grad:.1e}; "
    f"largest relative decrease under 400 random perturbations: {worst_opt:.1e} (<= 0 means none)")
assert worst_grad < 1e-8 and worst_opt <= 1e-12

# S2: coincident subspaces
d, r, T, m = 12, 3, 4, 5
A = rng.standard_normal((r, d))
As = [rng.standard_normal((r, r)) @ A for _ in range(T)]       # same row space
Ds = [rng.standard_normal((m, r)) @ a for a in As]
ex = exact(As, Ds)
Dbar = sum(Ds) / T
out(f"S2 coincident: ||Hbar - P|| = {np.abs(ex['H'] - proj(A.T)).max():.1e}, "
    f"||tauH - Dbar||/||Dbar|| = {np.linalg.norm(ex['tau'] - Dbar) / np.linalg.norm(Dbar):.1e}")

# S3: mutually orthogonal subspaces
for d, r, T in [(8, 2, 4), (64, 16, 4), (40, 5, 8)]:
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    As = [rng.standard_normal((r, r)) @ Q[:, t * r:(t + 1) * r].T for t in range(T)]
    Ds = [rng.standard_normal((7, r)) @ a for a in As]
    ex = exact(As, Ds)
    Dbar = sum(Ds) / T
    amp2 = np.linalg.norm(ex["tau"], 2) / np.linalg.norm(Dbar, 2)
    out(f"S3 orthogonal d={d} r={r} T={T}: nonzero eigenvalues of Hbar in "
        f"[{ex['eig'].min():.6f}, {ex['eig'].max():.6f}] (1/T = {1/T:.6f}); "
        f"amplification Frobenius {ex['amp']:.6f}, spectral {amp2:.6f} (T = {T})")
    assert abs(ex["amp"] - T) < 1e-9 and np.allclose(ex["eig"], 1 / T)

# S4: identical subspaces, exactly (sympy) for small sizes and numerically for r = 16
for T, r in [(2, 1), (3, 2), (4, 2)]:
    V = sp.Matrix(sp.eye(r)).col_join(sp.zeros(1, r))            # orthonormal basis
    M = sp.Matrix.hstack(*[V] * T)
    sv = sorted(sp.sqrt(e) for e, k in (M.T * M).eigenvals().items() for _ in range(k))
    out(f"S4 exact T={T} r={r}: singular values {sv}")
    assert sv.count(sp.sqrt(T)) == r and sv.count(0) == (T - 1) * r
V = orth(rng.standard_normal((512, 16)))
sv = np.linalg.svd(np.hstack([V] * 4), compute_uv=False)
out(f"S4 numeric T=4 r=16: top 16 = {sv[:16].min():.12f}..{sv[:16].max():.12f}, "
    f"rest <= {sv[16:].max():.1e}")

# S5: gauge invariance
d, r, T = 30, 4, 3
As = [rng.standard_normal((r, d)) for _ in range(T)]
Bs = [rng.standard_normal((9, r)) for _ in range(T)]
Qs = [rng.standard_normal((r, r)) for _ in range(T)]
As2 = [Q @ A for Q, A in zip(Qs, As)]
Bs2 = [B @ np.linalg.inv(Q) for B, Q in zip(Bs, Qs)]
dW = max(np.abs(B @ A - B2 @ A2).max() for A, B, A2, B2 in zip(As, Bs, As2, Bs2))
dH = np.abs(sum(proj(A.T) for A in As) - sum(proj(A.T) for A in As2)).max()
c1 = np.linalg.svd(orth(As[0].T).T @ orth(As[1].T), compute_uv=False)
c2 = np.linalg.svd(orth(As2[0].T).T @ orth(As2[1].T), compute_uv=False)
out(f"S5 gauge: max |dW| = {dW:.1e}, max |dHbar| = {dH:.1e}, max |dcos| = {np.abs(c1 - c2).max():.1e}")

# S6: rank-deficient B: an edit of A that keeps B A changes the row space (exact)
A1 = sp.Matrix([[1, 0, 0, 0], [0, 1, 0, 0]])
A2 = sp.Matrix([[1, 0, 0, 0], [0, 1, 0, 0]])                   # shared initial A
B1 = sp.Matrix([[1, 0], [2, 0]])                               # second column zero
A1e = sp.Matrix([[1, 0, 0, 0], [0, 0, 1, 0]])                  # second row replaced
assert B1 * A1 == B1 * A1e


def cosines(Aa, Ab):
    Qa = sp.Matrix(Aa.T).QRdecomposition()[0]
    Qb = sp.Matrix(Ab.T).QRdecomposition()[0]
    return sorted(sp.sqrt(e) for e, k in ((Qa.T * Qb).T * (Qa.T * Qb)).eigenvals().items()
                  for _ in range(k))


out(f"S6 B1 A1 == B1 A1' (behaviour kept): True; cosines with A2 before {cosines(A1, A2)}, "
    f"after {cosines(A1e, A2)}")

# S7: relative distance of independent Kaiming-uniform draws
for d, r in [(4096, 16), (3584, 16), (4096, 8), (512, 4)]:
    vals = []
    for _ in range(20):
        A = [rng.uniform(-1, 1, (r, d)) / np.sqrt(d) for _ in range(4)]
        vals.append(np.mean([np.linalg.norm(A[i] - A[0]) / np.linalg.norm(A[0]) for i in (1, 2, 3)]))
    out(f"S7 d={d} r={r}: relative distance {np.mean(vals):.4f} +- {np.std(vals):.4f} "
        f"(sqrt 2 = {np.sqrt(2):.4f})")

# S8: operation count of Algorithm 1, per layer
T, r, d = sp.symbols("T r d", positive=True)
qr_cost = T * 2 * d * r ** 2                 # Householder QR of each d x r A_t^T
pair_cost = sp.binomial(T, 2) * (2 * d * r ** 2 + 10 * r ** 3)   # V_i^T V_j and its SVD
total = sp.expand(qr_cost + pair_cost.expand(func=True))
out(f"S8 operation count: {total}  ->  leading term in d: "
    f"{sp.limit(total / (T ** 2 * r ** 2 * d), d, sp.oo)} * T^2 r^2 d as d grows "
    f"(the T*d*r^2 QR term is lower order in T)")
out.save()
