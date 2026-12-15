"""P1 (Proposition prop:drift), the block form and the Schur complement
(app_theory.tex lines 7-38).

S1  P_t = (W0+X_t) C_t (W0+X_t)^T, C_t = (I + X_t^T X_t)^{-1}, is the orthogonal
    projector onto V_t                                         [numeric]
S2  blocks: W0^T P_t W0 = C_t, P_perp P_t W0 = X_t C_t,
    P_perp P_t P_perp = X_t C_t X_t^T                            [exact, all sizes]
S3  C_t = I - X^T X + O(||X||^4)                                 [numeric orders]
S4  H00 = I - O(X^2), H10 = Xbar + O(X^3), H11 = mean X X^T + O(X^4)   [orders]
S5  (1/T) sum X_t X_t^T - Xbar Xbar^T = (1/T) sum (X_t-Xbar)(X_t-Xbar)^T
                                                                 [exact for T=2..8]
S6  S = H11 - H10 H00^{-1} H10^T = Sigma_X + O(X^4)              [numeric orders]
S7  rank Sigma_X <= (T-1) r, attained for Tr <= d in general position;
    Hbar then has Tr nonzero eigenvalues                         [numeric]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cohort import SKILL, Tee, orth, proj  # noqa: E402
sys.path.insert(0, SKILL)

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from nc_rewrite import rewrite  # noqa: E402

out = Tee(HERE / "P1_blocks.out.txt")
rng = np.random.default_rng(1)

# ------------------------------------------------------------------ S2 exact
W, Wt, X, Xt, C = sp.symbols("W Wt X Xt C", commutative=False)
rules = [([Wt, W], []), ([Wt, X], 0), ([Xt, W], 0)]   # W0^T W0 = I, W0^T X = 0
P = (W + X) * C * (Wt + Xt)
Pp = 1 - W * Wt
b00 = rewrite(Wt * P * W - C, rules)
b10 = rewrite(Pp * P * W - X * C, rules)
b11 = rewrite(Pp * P * Pp - X * C * Xt, rules)
out("S2 W0^T P W0 - C            ->", b00)
out("S2 P_perp P W0 - X C        ->", b10)
out("S2 P_perp P P_perp - X C X^T->", b11)
assert b00 == 0 and b10 == 0 and b11 == 0

# ------------------------------------------------------------------ S5 exact
for T in range(2, 9):
    Xs = sp.symbols(" ".join(f"X{i}" for i in range(T)), commutative=False)
    Xts = sp.symbols(" ".join(f"Xt{i}" for i in range(T)), commutative=False)
    Xb, Xbt = sum(Xs) / T, sum(Xts) / T
    lhs = sum(Xs[i] * Xts[i] for i in range(T)) / T - Xb * Xbt
    rhs = sum((Xs[i] - Xb) * (Xts[i] - Xbt) for i in range(T)) / T
    diff = sp.expand(lhs - rhs)
    out(f"S5 T={T}: lhs - rhs ->", diff)
    assert diff == 0


# ------------------------------------------------------------------ numerics
def config(d, r, T, kind="iso"):
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    W0 = Q[:, :r]
    Pp_ = np.eye(d) - W0 @ W0.T
    Xs = []
    for _ in range(T):
        if kind == "iso":
            Z = rng.standard_normal((d, r))
        else:                                    # strongly uneven spread
            Z = (rng.standard_normal((d, 2)) @ rng.standard_normal((2, r))
                 + 1e-2 * rng.standard_normal((d, r)))
        Xs.append(Pp_ @ Z / np.linalg.norm(Pp_ @ Z, 2))
    return W0, Pp_, Xs


def blocks(W0, Pp_, Xs):
    T = len(Xs)
    Ps = []
    for x in Xs:
        F = W0 + x
        Ps.append(F @ np.linalg.inv(np.eye(F.shape[1]) + x.T @ x) @ F.T)
    H = sum(Ps) / T
    return Ps, H, W0.T @ H @ W0, Pp_ @ H @ W0, Pp_ @ H @ Pp_


# S1: projector property
worst = 0.0
for d, r, T in [(5, 1, 2), (8, 2, 3), (12, 3, 4), (40, 4, 4)]:
    for kind in ("iso", "aniso"):
        W0, Pp_, Xs = config(d, r, T, kind)
        for s in (1e-3, 0.3, 3.0):
            Ps, *_ = blocks(W0, Pp_, [s * x for x in Xs])
            for P_, x in zip(Ps, Xs):
                Vt = proj(W0 + s * x)
                worst = max(worst, np.abs(P_ - Vt).max(), np.abs(P_ @ P_ - P_).max(),
                            np.abs(P_ - P_.T).max())
out(f"S1 max deviation of (W0+X)C(W0+X)^T from the projector onto V_t: {worst:.2e}")
assert worst < 1e-10


def slope(xs, ys):
    lx, ly = np.log(xs), np.log(ys)
    return float(np.polyfit(lx, ly, 1)[0])


# S3, S4, S6: orders of the remainders under X -> sX
svals = np.logspace(-3, -1, 9)
for d, r, T in [(8, 2, 3), (40, 4, 4), (96, 8, 4)]:
    for kind in ("iso", "aniso"):
        W0, Pp_, Xs = config(d, r, T, kind)
        rem = {k: [] for k in ("C", "H00", "H10", "H11", "S")}
        for s in svals:
            xs = [s * x for x in Xs]
            Ps, H, H00, H10, H11 = blocks(W0, Pp_, xs)
            x0 = xs[0]
            Ct = np.linalg.inv(np.eye(r) + x0.T @ x0)
            rem["C"].append(np.linalg.norm(Ct - (np.eye(r) - x0.T @ x0), 2))
            rem["H00"].append(np.linalg.norm(np.eye(r) - H00, 2))
            Xbar = sum(xs) / T
            rem["H10"].append(np.linalg.norm(H10 - Xbar, 2))
            rem["H11"].append(np.linalg.norm(H11 - sum(x @ x.T for x in xs) / T, 2))
            S = H11 - H10 @ np.linalg.inv(H00) @ H10.T
            Y = np.hstack([x - Xbar for x in xs])
            rem["S"].append(np.linalg.norm(S - Y @ Y.T / T, 2))
        sl = {k: slope(svals, v) for k, v in rem.items()}
        out(f"orders d={d} r={r} T={T} {kind}: " +
            "  ".join(f"{k} slope {v:.2f}" for k, v in sl.items()) +
            "   (claimed 4, 2, 3, 4, 4)")
        assert abs(sl["C"] - 4) < 0.1 and abs(sl["H00"] - 2) < 0.1
        assert abs(sl["H10"] - 3) < 0.1 and abs(sl["H11"] - 4) < 0.1
        assert abs(sl["S"] - 4) < 0.1

# S7: ranks
for d, r, T in [(8, 2, 4), (12, 3, 4), (64, 16, 4), (40, 4, 10)]:
    W0, Pp_, Xs = config(d, r, T, "iso")
    Xbar = sum(Xs) / T
    Y = np.hstack([x - Xbar for x in Xs])
    rk = np.linalg.matrix_rank(Y)
    Ps, H, *_ = blocks(W0, Pp_, [0.2 * x for x in Xs])
    ev = np.linalg.eigvalsh(H)
    nz = int((ev > 1e-10).sum())
    out(f"S7 d={d} r={r} T={T}: rank Y = {rk} (bound (T-1)r = {(T-1)*r}, d-r = {d-r}); "
        f"nonzero eigenvalues of Hbar = {nz} (Tr = {T*r})")
out.save()
