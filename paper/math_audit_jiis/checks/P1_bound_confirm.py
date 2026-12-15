"""Re-check, at 60 or 120 digits, every 'counterexample' falsify.search reported for the
relative bound of P1_item1.py (Part B). A float64 hit is a disproof only if it
survives exact or high-precision arithmetic (step-checks.md, section 11).
"""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cohort import Tee  # noqa: E402

import mpmath as mp  # noqa: E402

mp.mp.dps = int(sys.argv[1]) if len(sys.argv) > 1 else 60
out = Tee(HERE / f"P1_bound_confirm_{mp.mp.dps}.out.txt")


def mat(rows):
    return mp.matrix([[mp.mpf(v) for v in row] for row in rows])


def spec(M):
    E, _ = mp.eigsy(M)
    return sorted(E[i] for i in range(M.rows))


def check(path):
    ce = json.load(open(path))["counterexample"]
    if not ce:
        return None
    inp = ce["inputs"]
    s = mp.mpf(inp["s"])
    Zs = [mat(inp[k]) for k in sorted(k for k in inp if k.startswith("Z"))]
    d, r, T = Zs[0].rows, Zs[0].cols, len(Zs)
    W0 = mp.matrix(d, r)
    for i in range(r):
        W0[i, i] = 1
    Pp = mp.eye(d) - W0 * W0.T
    Xs = [Pp * Z for Z in Zs]
    norms = [mp.sqrt(max(spec(X.T * X))) for X in Xs]
    m = max(norms)
    Xs = [X * (s / m) for X in Xs]
    Hb = mp.matrix(d, d)
    for X in Xs:
        F = W0 + X
        Hb += F * mp.inverse(mp.eye(r) + X.T * X) * F.T
    Hb /= T
    Xbar = sum(Xs[1:], Xs[0]) / T
    Sig = mp.matrix(d, d)
    for X in Xs:
        D = X - Xbar
        Sig += D * D.T
    Sig /= T
    # Sigma restricted to V0perp = the trailing (d - r) coordinates, since W0 = e_1..e_r
    Ssub = mp.matrix(d - r, d - r)
    for i in range(d - r):
        for j in range(d - r):
            Ssub[i, j] = Sig[r + i, r + j]
    h = spec(Hb)
    sg = spec(Ssub)
    xi = max(mp.sqrt(max(spec(X.T * X))) for X in Xs)
    xb = mp.sqrt(max(spec(Xbar.T * Xbar)))
    L = (1 - xi ** 4 / (1 - xi ** 2)) / ((1 + xi ** 2) * (1 + xb ** 2))
    worst_up = worst_lo = mp.mpf(-1)
    for hk, sk in zip(h[: d - r], sg):
        if sk > mp.mpf(10) ** -50:
            worst_up = max(worst_up, (hk - sk) / sk)
            worst_lo = max(worst_lo, (L * sk - hk) / sk)
        else:                                   # a zero of Sigma must be a zero of Hbar
            worst_up = max(worst_up, abs(hk) * mp.mpf(10) ** 40)
    top = h[d - r:]
    v_top = max(1 / (1 + xi ** 2) - min(top), max(top) - 1)
    return d, r, T, xi, worst_up, worst_lo, v_top, min(sg[i] for i in range(len(sg)) if sg[i] > mp.mpf(10) ** -50)


for p in sorted(glob.glob(str(HERE / "P1_bound_*.json"))):
    res = check(p)
    if res is None:
        out(f"{Path(p).name}: no counterexample")
        continue
    d, r, T, xi, up, lo, top, smin = res
    tol = mp.mpf(10) ** (-(mp.mp.dps // 2))    # rounding noise shrinks with dps; a real violation does not
    ok = up <= tol and lo <= tol and top <= tol
    out(f"{Path(p).name}: d={d} r={r} T={T} xi={mp.nstr(xi, 4)}  smallest nonzero "
        f"lam(Sigma)={mp.nstr(smin, 3)}  at {mp.mp.dps} digits: upper {mp.nstr(up, 3)}, "
        f"lower {mp.nstr(lo, 3)}, top {mp.nstr(top, 3)} -> "
        f"{'bound HOLDS (float64 artefact' + (', upper bound attained' if abs(up) <= tol else '') + ')' if ok else 'BOUND VIOLATED'}")
out.save()
