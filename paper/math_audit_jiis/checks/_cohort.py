"""Shared helpers for the math audit of the JIIS paper (numpy only, float64).

This is an independent implementation of the paper's definitions, written from
the text (s2_background.tex, s4_theory.tex, app_theory.tex), not from the
authors' code:

  V_t   = row space of A_t,  P_t = orthogonal projector onto V_t
  Hbar  = (1/T) sum_t P_t
  kappa = largest / smallest nonzero eigenvalue of Hbar
  tauH  = Dbar Hbar^+,  amplification = ||tauH||_F / ||Dbar||_F
  X_t   = P_perp A_t^T (W0^T A_t^T)^{-1}           (tilt, eq:tilt)
  Y     = [X_1 - Xbar, ..., X_T - Xbar],  Sigma_X = Y Y^T / T
  prediction: kappa_hat = 1 / lambda_min^+(Sigma_X),
              tauH_hat  = a W0^T + b,  b = [M_t - Mbar]_t Y^+,  a = Mbar - b Xbar
"""
from __future__ import annotations

import os

import numpy as np

# Folder holding falsify.py (the paper-math-audit skill's scripts); set
# PAPER_MATH_AUDIT_SCRIPTS to rerun the checks that import it.
SKILL = os.environ.get("PAPER_MATH_AUDIT_SCRIPTS",
                       os.path.expanduser("~/.claude/skills/paper-math-audit/scripts"))


def orth(M):
    """Orthonormal basis of the column space of a full-column-rank M."""
    Q, _ = np.linalg.qr(M)
    return Q[:, : M.shape[1]]


def proj(M):
    Q = orth(M)
    return Q @ Q.T


def hbar(As):
    return sum(proj(A.T) for A in As) / len(As)


def range_eigs(H, rel=1e-10):
    ev = np.linalg.eigvalsh(H)
    return ev[ev > rel * ev[-1]]


def exact(As, Ds):
    """kappa(Hbar) on its range, tauH and the amplification (paper's definitions)."""
    T = len(As)
    H = hbar(As)
    nz = range_eigs(H)
    Dbar = sum(Ds) / T
    tau = Dbar @ np.linalg.pinv(H, rtol=1e-10, hermitian=True)
    return {"kappa": nz[-1] / nz[0], "amp": np.linalg.norm(tau) / np.linalg.norm(Dbar),
            "tau": tau, "H": H, "eig": nz}


def tilts(As, W0):
    d = W0.shape[0]
    Pp = np.eye(d) - W0 @ W0.T
    return [Pp @ A.T @ np.linalg.inv(W0.T @ A.T) for A in As]


def consensus_W0(As, r):
    V = np.hstack([orth(A.T) for A in As])
    U, _, _ = np.linalg.svd(V, full_matrices=False)
    return U[:, :r]


def predicted(As, Ds, W0):
    T, r = len(As), As[0].shape[0]
    X = tilts(As, W0)
    Xbar = sum(X) / T
    Y = np.hstack([x - Xbar for x in X])
    U, S, Vt = np.linalg.svd(Y, full_matrices=False)
    k = (T - 1) * r
    lam = S[k - 1] ** 2 / T
    Ms = [D @ (W0 + x) for D, x in zip(Ds, X)]
    Mbar = sum(Ms) / T
    R = np.hstack([m - Mbar for m in Ms])
    Yp = Vt[:k].T @ np.diag(1.0 / S[:k]) @ U[:, :k].T
    b = R @ Yp
    a = Mbar - b @ Xbar
    w = a @ W0.T + b
    Dbar = sum(Ds) / T
    return {"kappa_hat": 1.0 / lam, "amp_hat": np.linalg.norm(w) / np.linalg.norm(Dbar),
            "w": w, "X": X, "Xbar": Xbar, "Y": Y, "lam_min": lam, "a": a, "b": b}


def cohort(rng, d=512, r=16, T=4, m=64, eps=0.13, kind="iso", a0="gauss", rank=4, noise=0.05):
    """Synthetic shared cohort: A_t = A0 + E_t with ||E_t||_F = eps ||A0||_F.

    kind="iso": Gaussian E_t; kind="aniso": rank-`rank` E_t plus `noise` isotropic
    (the design of code/phase3/scripts/drift_theory_synthetic.py). a0="gauss" is
    that script's N(0, 1/d); a0="kaiming" is PEFT's kaiming_uniform_(a=sqrt 5),
    i.e. U(-1/sqrt d, 1/sqrt d).
    """
    if a0 == "gauss":
        A0 = rng.standard_normal((r, d)) / np.sqrt(d)
    else:
        A0 = rng.uniform(-1.0, 1.0, (r, d)) / np.sqrt(d)
    Es = []
    for _ in range(T):
        if kind == "iso":
            L = rng.standard_normal((r, d)) / np.sqrt(d)
        else:
            L = (rng.standard_normal((r, rank)) @ rng.standard_normal((rank, d)) / np.sqrt(d)
                 + noise * rng.standard_normal((r, d)) / np.sqrt(d))
        Es.append(eps * L * np.linalg.norm(A0) / np.linalg.norm(L))
    As = [A0 + E for E in Es]
    Bs = [rng.standard_normal((m, r)) for _ in range(T)]
    Ds = [B @ A for B, A in zip(Bs, As)]
    return A0, Es, As, Bs, Ds


class Tee:
    """Print and keep a copy, so every script saves its own output."""

    def __init__(self, path):
        self.path, self.lines = path, []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        self.lines.append(s)

    def save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")
