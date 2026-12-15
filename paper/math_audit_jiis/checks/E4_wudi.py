"""E4: WUDI-Merging (s6_merging.tex lines 48-59 and 81-95; app_merging.tex lines 62-77).

L(tau) = sum_t ||(tau - D_t) D_t^T||_F^2 / ||D_t||_F^2,  D_t = s B_t A_t.
S1  grad L = 2 sum_t (tau - D_t) D_t^T D_t / ||D_t||^2, so the matrix of the
    least-squares problem is M = sum_t D_t^T D_t / ||D_t||^2      [finite differences]
S2  range(M) = sum of the row spaces of the A_t when every B_t has full column
    rank; smaller otherwise                                        [numeric]
S3  on mutually orthogonal row spaces the plain sum minimises L (L = 0)
S4  L depends on tau only through tau D_t^T: components outside the row spaces
    are invisible
S5  the starting sum has exactly T times the norm of the mean update
S6  Adam's per-coordinate scaling moves tau out of the row spaces; plain gradient
    descent does not (illustration only; the paper calls this a description)
S7  the code's closed form tau = [sum w_t D_t (D_t^T D_t + w I)][sum w_t (D_t^T D_t + w I)]^{-1}
    is the stationary point of L(tau) + omega sum_t w_t ||tau - D_t||^2
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cohort import Tee, orth  # noqa: E402

import numpy as np  # noqa: E402

out = Tee(HERE / "E4_wudi.out.txt")
rng = np.random.default_rng(5)


def L(tau, Ds):
    return sum(np.linalg.norm((tau - D) @ D.T) ** 2 / np.linalg.norm(D) ** 2 for D in Ds)


def grad(tau, Ds):
    return sum(2 * (tau - D) @ D.T @ D / np.linalg.norm(D) ** 2 for D in Ds)


# S1
worst = 0.0
for m, d, r, T in [(3, 5, 1, 2), (4, 6, 2, 3), (6, 9, 2, 4)]:
    for _ in range(20):
        Ds = [rng.standard_normal((m, r)) @ rng.standard_normal((r, d)) for _ in range(T)]
        tau = rng.standard_normal((m, d))
        g = grad(tau, Ds)
        fd = np.zeros_like(tau)
        h = 1e-6
        for idx in np.ndindex(tau.shape):
            E = np.zeros_like(tau)
            E[idx] = h
            fd[idx] = (L(tau + E, Ds) - L(tau - E, Ds)) / (2 * h)
        worst = max(worst, np.linalg.norm(g - fd) / np.linalg.norm(fd))
out(f"S1 gradient formula vs central differences, 60 random cases: max relative error {worst:.1e}")
assert worst < 1e-6

# S2
d, r, T, m = 20, 3, 4, 6
As = [rng.standard_normal((r, d)) for _ in range(T)]
Bs = [rng.standard_normal((m, r)) for _ in range(T)]
M = sum((B @ A).T @ (B @ A) / np.linalg.norm(B @ A) ** 2 for A, B in zip(As, Bs))
span = np.hstack([orth(A.T) for A in As])
rk_M, rk_span = np.linalg.matrix_rank(M), np.linalg.matrix_rank(span)
inside = np.linalg.norm(M - proj_span @ M) if (proj_span := orth(span) @ orth(span).T) is not None else None
Bs_def = [B.copy() for B in Bs]
Bs_def[0][:, 0] = 0                          # B_1 loses a column: rank r - 1
M2 = sum((B @ A).T @ (B @ A) / np.linalg.norm(B @ A) ** 2 for A, B in zip(As, Bs_def))
out(f"S2 full-rank B: rank M = {rk_M}, dim of the sum of row spaces = {rk_span}, "
    f"||M - Pi M|| = {inside:.1e};  rank-deficient B_1: rank M = {np.linalg.matrix_rank(M2)}")

# S3 and S4
Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
As_o = [rng.standard_normal((r, r)) @ Q[:, t * r:(t + 1) * r].T for t in range(T)]
Ds_o = [rng.standard_normal((m, r)) @ A for A in As_o]
out(f"S3 orthogonal row spaces: L(sum D_t) = {L(sum(Ds_o), Ds_o):.1e} (relative to "
    f"L(0) = {L(np.zeros((m, d)), Ds_o):.2f})")
Ds = [B @ A for A, B in zip(As, Bs)]
Pperp = np.eye(d) - orth(span) @ orth(span).T
Z = rng.standard_normal((m, d)) @ Pperp
tau = rng.standard_normal((m, d))
out(f"S4 |L(tau + Z) - L(tau)| / L(tau) for Z outside the row spaces: "
    f"{abs(L(tau + Z, Ds) - L(tau, Ds)) / L(tau, Ds):.1e}")

# S5
Dbar = sum(Ds) / T
out(f"S5 ||sum D_t|| / ||Dbar|| = {np.linalg.norm(sum(Ds)) / np.linalg.norm(Dbar):.12f} (T = {T})")


# S6 illustration: Adam vs gradient descent from the sum, shared vs separated cohort
def run(As_, Bs_, opt, steps=300, lr=None):
    Ds = [B @ A for A, B in zip(As_, Bs_)]
    tau = sum(Ds).copy()
    span_ = orth(np.hstack([orth(A.T) for A in As_]))   # sum of the row spaces of the A_t
    Pp = np.eye(Ds[0].shape[1]) - span_ @ span_.T
    lr = lr if lr is not None else 1e-2 * np.abs(tau).mean()
    mom, vel = np.zeros_like(tau), np.zeros_like(tau)
    for k in range(1, steps + 1):
        g = grad(tau, Ds)
        if opt == "adam":
            mom = 0.9 * mom + 0.1 * g
            vel = 0.999 * vel + 0.001 * g * g
            mh, vh = mom / (1 - 0.9 ** k), vel / (1 - 0.999 ** k)
            tau = tau - lr * mh / (np.sqrt(vh) + 1e-8)
        else:
            tau = tau - lr * g / max(np.abs(g).max(), 1e-300)
    return (np.linalg.norm(tau @ Pp) ** 2 / np.linalg.norm(tau) ** 2,
            np.linalg.norm(tau) / np.linalg.norm(sum(Ds) / len(Ds)), L(tau, Ds) / L(sum(Ds), Ds))


d, r, T, m = 128, 8, 4, 32
A0 = rng.uniform(-1, 1, (r, d)) / np.sqrt(d)
shared_A = [A0 + 0.13 * np.linalg.norm(A0) * E / np.linalg.norm(E)
            for E in [rng.standard_normal((r, d)) for _ in range(T)]]
sep_A = [rng.uniform(-1, 1, (r, d)) / np.sqrt(d) for _ in range(T)]
Bs6 = [rng.standard_normal((m, r)) for _ in range(T)]
for name, As_ in (("shared", shared_A), ("separated", sep_A)):
    for opt in ("adam", "gd"):
        frac, amp, loss = run(As_, Bs6, opt)
        out(f"S6 {name:9s} {opt:4s}: share of ||tau||^2 outside the row spaces {frac:.2e}; "
            f"||tau||/||Dbar|| {amp:.2f}; L(tau)/L(sum) {loss:.3f}")

# S7 closed form of the code
d, r, T, m = 12, 2, 4, 5
Ds = [rng.standard_normal((m, r)) @ rng.standard_normal((r, d)) for _ in range(T)]
om = 1e-3
ws = [1 / np.linalg.norm(D) ** 2 for D in Ds]
den = sum(w * (D.T @ D + om * np.eye(d)) for w, D in zip(ws, Ds))
num = sum(w * (D @ D.T @ D + om * D) for w, D in zip(ws, Ds))
tau = np.linalg.solve(den, num.T).T
g = grad(tau, Ds) + 2 * om * sum(w * (tau - D) for w, D in zip(ws, Ds))
out(f"S7 gradient of L + omega sum w_t ||tau - D_t||^2 at the code's closed form: "
    f"{np.linalg.norm(g) / np.linalg.norm(num):.1e} (relative)")
assert np.linalg.norm(g) / np.linalg.norm(num) < 1e-10
out.save()
