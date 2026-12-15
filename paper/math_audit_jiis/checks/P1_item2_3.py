"""P1 items 2 and 3 (s4_theory.tex lines 32-36; app_theory.tex lines 40-62).

Item 2  tauH ~ a W0^T + b, b = [M_t - Mbar]_t Y^+, a = Mbar - b Xbar.
  S1  D_t = D_t P_t (each update lies in its own row space)
  S2  tauH = Dbar Hbar^+ satisfies w P_t = D_t for every t when Tr <= d
      (general position), and is the minimum-norm such w
  S3  w(W0 + X_t) = M_t for all t  <=>  w P_t = D_t P_t for all t
  S4  the approximation w_hat = a W0^T + b satisfies every constraint EXACTLY;
      tauH = w_hat Pi_range(Hbar); so ||tauH|| <= ||w_hat||
  S5  the dropped coupling costs a relative O(||Xbar||); with the consensus W0,
      ||Xbar|| is O(xi^3), not zero
Item 3  E_t -> s E_t (B_t fixed):
  S6  X_t(s) = s X_t' + O(s^2)
  S7  kappa ~ s^-2 and amplification ~ s^-1 as s -> 0
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cohort import (Tee, cohort, consensus_W0, exact, orth, predicted,  # noqa: E402
                     proj, tilts)

import numpy as np  # noqa: E402

out = Tee(HERE / "P1_item2_3.out.txt")
rng = np.random.default_rng(11)


def rel(a, b):
    return np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300)


out("item 2 on synthetic cohorts (d=512, r=16, T=4, m=64)")
out(" kind  eps   W0         S1 D=DP   S2 interp  S2 vs w_hat  S4 w_hat interp  "
    "S4 tau=w_hat Pi  ||Xbar||  rel.err(w_hat)  err/||Xbar||  amp_hat/amp")
for kind in ("iso", "aniso"):
    for eps in (0.05, 0.13, 0.30):
        A0, Es, As, Bs, Ds = cohort(rng, eps=eps, kind=kind, a0="kaiming")
        ex = exact(As, Ds)
        tau, H = ex["tau"], ex["H"]
        Ps = [proj(A.T) for A in As]
        s1 = max(rel(D @ P, D) for D, P in zip(Ds, Ps))
        s2 = max(rel(tau @ P, D) for D, P in zip(Ds, Ps))
        # range projector of Hbar
        U, S, _ = np.linalg.svd(H)
        k = int((S > 1e-10 * S[0]).sum())
        Pi = U[:, :k] @ U[:, :k].T
        for wname, W0 in (("saved", orth(A0.T)), ("consensus", consensus_W0(As, 16))):
            pr = predicted(As, Ds, W0)
            w = pr["w"]
            X = pr["X"]
            Ms = [D @ (W0 + x) for D, x in zip(Ds, X)]
            s4a = max(rel(w @ (W0 + x), M) for x, M in zip(X, Ms))
            s4b = rel(w @ Pi, tau)
            nb = np.linalg.norm(pr["Xbar"], 2)
            err = rel(w, tau)
            minnorm = np.linalg.norm(tau) <= np.linalg.norm(w) * (1 + 1e-8)   # tolerance of the kappa ~ 1e6 solve
            out(f" {kind:5s} {eps:.2f}  {wname:9s}  {s1:.1e}   {s2:.1e}    "
                f"{'min-norm' if minnorm else 'NOT MIN'}     {s4a:.1e}          {s4b:.1e}"
                f"          {nb:.4f}    {err:.2e}        {err / max(nb, 1e-300):.3f}"
                f"         {pr['amp_hat'] / ex['amp']:.4f}")
            assert s1 < 1e-10 and s2 < 1e-6 and s4a < 1e-6 and s4b < 1e-6 and minnorm

# S5: with the consensus W0, ||Xbar|| scales as xi^3
out("\nS5 consensus W0: ||Xbar|| against xi = max ||X_t|| under E -> sE")
A0, Es, As, Bs, Ds = cohort(rng, eps=0.13, kind="aniso", a0="kaiming")
xs, nbs = [], []
for s in np.logspace(-2.5, -0.5, 9):
    As_s = [A0 + s * E for E in Es]
    W0 = consensus_W0(As_s, 16)
    X = tilts(As_s, W0)
    xs.append(max(np.linalg.norm(x, 2) for x in X))
    nbs.append(np.linalg.norm(sum(X) / 4, 2))
sl = np.polyfit(np.log(xs), np.log(nbs), 1)[0]
out(f"   log-log slope of ||Xbar|| on xi: {sl:.2f} (3 means Xbar = O(xi^3)); "
    f"at the largest s: xi = {xs[-1]:.3f}, ||Xbar|| = {nbs[-1]:.2e}")

# S6, S7: item 3
out("\nitem 3: rescale E_t -> s E_t with B_t fixed (anisotropic cohort, eps=0.13)")
X1 = tilts([A0 + E for E in Es], orth(A0.T))
d = A0.shape[1]
W0 = orth(A0.T)
G = W0.T @ A0.T
Xlin = [(np.eye(d) - W0 @ W0.T) @ E.T @ np.linalg.inv(G) for E in Es]   # first-order tilt
svals = np.logspace(-2, 0, 9)   # below s = 0.01, kappa > 1e9 and float64 range detection fails
kap, amp, s6 = [], [], []
for s in svals:
    As_s = [A0 + s * E for E in Es]
    Ds_s = [B @ A for B, A in zip(Bs, As_s)]
    ex = exact(As_s, Ds_s)
    kap.append(ex["kappa"])
    amp.append(ex["amp"])
    Xs = tilts(As_s, W0)
    s6.append(max(np.linalg.norm(x - s * xl, 2) for x, xl in zip(Xs, Xlin)))
lk, la, ls = np.log(kap), np.log(amp), np.log(svals)
loc_k = np.diff(lk) / np.diff(ls)
loc_a = np.diff(la) / np.diff(ls)
sl6 = np.polyfit(ls[:5], np.log(s6[:5]), 1)[0]
out(f"   S6 slope of ||X_t(s) - s X_t'|| on s (small s): {sl6:.2f} (2 means O(s^2))")
out("   s        kappa       amp      local slope kappa  local slope amp")
for i, s in enumerate(svals):
    sk = f"{loc_k[i]:.3f}" if i < len(loc_k) else ""
    sa = f"{loc_a[i]:.3f}" if i < len(loc_a) else ""
    out(f"   {s:.4f}  {kap[i]:.4e}  {amp[i]:9.2f}   {sk:>8s}           {sa:>8s}")
fit_k = np.polyfit(ls[np.log10(svals) >= np.log10(0.05)], lk[np.log10(svals) >= np.log10(0.05)], 1)[0]
fit_a = np.polyfit(ls[np.log10(svals) >= np.log10(0.05)], la[np.log10(svals) >= np.log10(0.05)], 1)[0]
out(f"   fitted slopes over s in [0.05, 1] (the paper's range): kappa {fit_k:.3f}, amp {fit_a:.3f}")
assert np.all(np.abs(loc_k + 2) < 0.01) and np.all(np.abs(loc_a + 1) < 0.01)
out.save()
