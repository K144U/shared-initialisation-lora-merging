"""P1 item 1: the spectrum of Hbar and kappa(Hbar) ~ 1/lambda_min^+(Sigma_X).

Part A  The appendix derives item 1 from S = Sigma_X + O(||X||^4), an ABSOLUTE
        error. In the regime the paper studies, lambda_min^+(Sigma_X) is far
        smaller than ||X||^4, so that error term cannot control the smallest
        eigenvalue. A_toy gives an exact 3 x 2 example; A_regime evaluates
        t^4 kappa on the paper's own table (t = median tilt norm).
Part B  A two-sided RELATIVE bound that does control it (derived in REPORT.md):
        with xi = max_t ||X_t||_2 < 1, x = ||Xbar||_2 and k = 1..d-r (ascending),
            L * lam_k(Sigma_X|V0perp) <= lam_k(Hbar) <= lam_k(Sigma_X|V0perp),
            L = (1 - xi^4/(1 - xi^2)) / ((1 + xi^2)(1 + x^2)),
        and the top r eigenvalues of Hbar lie in [1/(1 + xi^2), 1].
        Attacked with falsify.search on small adversarial shapes.
Part C  Item 1 on synthetic cohorts at the measured 13% displacement, with the
        saved start and the consensus subspace as W0.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cohort import (SKILL, Tee, cohort, consensus_W0, exact, orth,  # noqa: E402
                     predicted, tilts)
sys.path.insert(0, SKILL)

import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402
from falsify import Mat, Real, search  # noqa: E402

out = Tee(HERE / "P1_item1.out.txt")

# ------------------------------------------------------------- A_toy (exact)
x, dl = sp.symbols("x delta", positive=True)
v1 = sp.Matrix([1, x, dl])
v2 = sp.Matrix([1, x, -dl])
H = (v1 * v1.T / (v1.T * v1)[0] + v2 * v2.T / (v2.T * v2)[0]) / 2
ev = [sp.simplify(e) for e in H.eigenvals()]
ev_nz = [e for e in ev if sp.simplify(e) != 0]
lam_min = sp.simplify(min(ev_nz, key=lambda e: e.subs({x: sp.Rational(1, 4), dl: sp.Rational(1, 100)})))
lam_max = sp.simplify(max(ev_nz, key=lambda e: e.subs({x: sp.Rational(1, 4), dl: sp.Rational(1, 100)})))
kappa = sp.simplify(lam_max / lam_min)
# tilts off W0 = e1: X1 = (0, x, delta), X2 = (0, x, -delta); Sigma_X = delta^2 e3 e3^T
sigma_min = dl ** 2
out("A_toy  Hbar nonzero eigenvalues:", ev_nz)
out("A_toy  exact kappa =", kappa, "  predicted 1/lambda_min^+(Sigma_X) =", 1 / sigma_min)
out("A_toy  predicted/exact =", sp.simplify((1 / sigma_min) / kappa))
assert sp.simplify(kappa - (1 + x ** 2) / dl ** 2) == 0
assert sp.simplify(lam_min - dl ** 2 / (1 + x ** 2 + dl ** 2)) == 0
for xv, dv in [(0.26, 0.01), (0.26, 0.001), (0.5, 0.01)]:
    out(f"A_toy  x={xv}, delta={dv}: ||X||^4 = {(xv**2 + dv**2)**2:.3e}  vs  "
        f"lambda_min^+(Sigma_X) = {dv**2:.1e}  (ratio {(xv**2 + dv**2)**2 / dv**2:.0f}); "
        f"relative error of the prediction = {xv**2:.3f}")
# With the consensus W0 (top eigenvector of Hbar) the same example is exact:
# tilts +-delta/sqrt(1+x^2) e3, Xbar = 0, Sigma_X = delta^2/(1+x^2) e3 e3^T.
out("A_toy  consensus W0: 1/lambda_min^+(Sigma_X) = (1+x^2)/delta^2 = exact kappa")

# ------------------------------------------------------------- A_regime
rows = [("baseline", 0.259, 1.11e4), ("lr/3", 0.134, 5.53e4), ("lr x3", 0.575, 1.24e3),
        ("1 epoch", 0.182, 2.16e4), ("4 epochs", 0.409, 4.82e3), ("A lr x4", 0.260, 1.08e4),
        ("LoRA+", 0.258, 1.09e4), ("A0 x0.25", 0.826, 1.21e3)]
for name, t, k in rows:
    out(f"A_regime {name:9s} t = {t:.3f}, kappa = {k:.3g}: t^4 = {t**4:.2e}, "
        f"lambda_min ~ 1/kappa = {1/k:.2e}, t^4 * kappa = {t**4 * k:.0f}")


# ------------------------------------------------------------- B: the bound
def spectra(W0, Xs):
    d, r = W0.shape
    T = len(Xs)
    Hb = sum((W0 + X) @ np.linalg.inv(np.eye(r) + X.T @ X) @ (W0 + X).T for X in Xs) / T
    Xbar = sum(Xs) / T
    Y = np.hstack([X - Xbar for X in Xs])
    U = np.linalg.svd(np.eye(d) - W0 @ W0.T)[0][:, : d - r]      # basis of V0perp
    sig = np.linalg.eigvalsh(U.T @ (Y @ Y.T / T) @ U)             # d - r values
    h = np.linalg.eigvalsh(Hb)
    xi = max(np.linalg.norm(X, 2) for X in Xs)
    xb = np.linalg.norm(Xbar, 2)
    return h, sig, xi, xb


def bound_violation(W0, Xs, floor=1e-10):
    h, sig, xi, xb = spectra(W0, Xs)
    r = W0.shape[1]
    L = (1 - xi ** 4 / (1 - xi ** 2)) / ((1 + xi ** 2) * (1 + xb ** 2))
    low, top = h[:-r], h[-r:]
    scale = np.maximum(sig, floor)
    v_up = (low - sig) / scale
    v_lo = (L * sig - low) / scale
    v_top = max(1 / (1 + xi ** 2) - top.min(), top.max() - 1)
    return max(v_up.max(), v_lo.max(), v_top) - 1e-6


def make_claim(d, r, T):
    W0 = np.eye(d)[:, :r]
    Pp = np.eye(d) - W0 @ W0.T

    def claim(s, **Z):
        Xs = [Pp @ Z[f"Z{i}"] for i in range(T)]
        m = max(np.linalg.norm(X, 2) for X in Xs)
        if m < 1e-12:
            return None
        Xs = [s * X / m for X in Xs]                 # xi = s exactly
        return bound_violation(W0, Xs)
    return claim


for d, r, T in [(3, 1, 2), (4, 1, 3), (3, 1, 4), (5, 2, 2), (6, 2, 3), (8, 2, 4), (9, 3, 3)]:
    kw = {f"Z{i}": Mat(d, r) for i in range(T)}
    res = search(make_claim(d, r, T), kind="violation", s=Real(1e-3, 0.95), seed=0,
                 time_limit=40, name=f"P1.bound d={d} r={r} T={T}", **kw)
    out(res.report())
    res.save(str(HERE / f"P1_bound_{d}x{r}x{T}.json"))

# ------------------------------------------------------------- C: item 1 on cohorts
rng = np.random.default_rng(7)
out("\nC  synthetic cohorts, d=512 r=16 T=4 (the appendix's setting)")
out("   kind  a0       eps   W0         xi     ||Xbar||  kappa_exact  "
    "pred/exact  min,max lam_k(Hbar)/lam_k(Sigma)  L(bound)  "
    "||S-Sigma||/lam_min(Sigma)")
for kind in ("iso", "aniso"):
    for a0 in ("gauss", "kaiming"):
        for eps in (0.05, 0.13, 0.30):
            A0, Es, As, Bs, Ds = cohort(rng, eps=eps, kind=kind, a0=a0)
            ex = exact(As, Ds)
            for wname, W0 in (("saved", orth(A0.T)), ("consensus", consensus_W0(As, 16))):
                Xs = tilts(As, W0)
                h, sig, xi, xb = spectra(W0, Xs)
                r = 16
                small = h[:-r][-(3 * r):]
                sg = sig[-(3 * r):]
                ratio = small / sg
                L = (1 - xi ** 4 / (1 - xi ** 2)) / ((1 + xi ** 2) * (1 + xb ** 2))
                pr = predicted(As, Ds, W0)
                # the Schur complement's absolute error, as the appendix bounds it
                d = W0.shape[0]
                Hb = ex["H"]
                Pp = np.eye(d) - W0 @ W0.T
                H00, H10, H11 = W0.T @ Hb @ W0, Pp @ Hb @ W0, Pp @ Hb @ Pp
                S = H11 - H10 @ np.linalg.inv(H00) @ H10.T
                Y = pr["Y"]
                absdev = np.linalg.norm(S - Y @ Y.T / 4, 2)
                out(f"   {kind:5s} {a0:8s} {eps:.2f}  {wname:9s}  {xi:.3f}  {xb:.3f}    "
                    f"{ex['kappa']:.3e}    {pr['kappa_hat'] / ex['kappa']:.4f}      "
                    f"{ratio.min():.4f}, {ratio.max():.4f}                {L:.3f}     "
                    f"{absdev / pr['lam_min']:.1f}")
                assert ratio.max() <= 1 + 1e-6 and ratio.min() >= L - 1e-6
out.save()
