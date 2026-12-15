"""E6: s3_collapse.tex lines 50-53.

S1  the row space of BA lies in the row space of A                    [exact]
S2  d/dA f(W0 + s B A) = s B^T (df/dW): the gradient in A is linear in B,
    and it vanishes at B = 0, while the gradient in B, s (df/dW) A^T, does not
    [exact for a generic polynomial loss with symbolic entries]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cohort import Tee  # noqa: E402

import sympy as sp  # noqa: E402

out = Tee(HERE / "E6_gradient.out.txt")
m, r, d = 3, 2, 4
B = sp.Matrix(m, r, lambda i, j: sp.Symbol(f"b{i}{j}"))
A = sp.Matrix(r, d, lambda i, j: sp.Symbol(f"a{i}{j}"))
W0 = sp.Matrix(m, d, lambda i, j: sp.Symbol(f"w{i}{j}"))
G = sp.Matrix(m, d, lambda i, j: sp.Symbol(f"g{i}{j}"))
s = sp.Symbol("s")

# S1: B A = B (A), so every row of BA is a combination of the rows of A
x = sp.Matrix(1, m, lambda i, j: sp.Symbol(f"x{j}"))
row = x * B * A
coef = x * B
out("S1 any row combination of BA minus the same combination of A's rows:",
    sp.expand(row - coef * A) == sp.zeros(1, d))

# S2: a generic polynomial loss in W (linear, quadratic and quartic parts)
W = W0 + s * B * A
f = sum(G[i, j] * W[i, j] + W[i, j] ** 2 / 2 + W[i, j] ** 4 for i in range(m) for j in range(d))
Wsym = sp.Matrix(m, d, lambda i, j: sp.Symbol(f"W{i}{j}"))
fW = sum(G[i, j] * Wsym[i, j] + Wsym[i, j] ** 2 / 2 + Wsym[i, j] ** 4 for i in range(m) for j in range(d))
dfdW = sp.Matrix(m, d, lambda i, j: sp.diff(fW, Wsym[i, j])).subs(dict(zip(list(Wsym), list(W))))
gA = sp.Matrix(r, d, lambda i, j: sp.diff(f, A[i, j]))
gB = sp.Matrix(m, r, lambda i, j: sp.diff(f, B[i, j]))
out("S2 grad_A f - s B^T df/dW == 0:", sp.expand(gA - s * B.T * dfdW) == sp.zeros(r, d))
out("S2 grad_B f - s df/dW A^T == 0:", sp.expand(gB - s * dfdW * A.T) == sp.zeros(m, r))
zeroB = {b: 0 for b in B}
out("S2 grad_A f at B = 0 is zero:", sp.expand(gA.subs(zeroB)) == sp.zeros(r, d))
out("S2 grad_B f at B = 0 is s (G + W0 + 4 W0^3) A^T, not zero:",
    sp.expand(gB.subs(zeroB) - s * (G + W0 + 4 * W0.applyfunc(lambda w: w ** 3)) * A.T) == sp.zeros(m, r))
out.save()
