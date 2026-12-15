"""Exact identities in a free noncommutative algebra, with rewriting rules.

Matrix symbols are SymPy noncommutative symbols, so an identity verified here
holds for every size of matrix that makes the products defined. Hypotheses such
as W0^T W0 = I or G^{-1} G = I enter only as explicit rewriting rules
(a contiguous run of factors replaced by another run), so nothing else is
assumed: in particular no two symbols are allowed to commute.
"""
from __future__ import annotations

import sympy as sp


def _flatten(f):
    """A noncommutative factor as a list of atoms (powers and products unrolled)."""
    if isinstance(f, sp.Pow) and f.exp.is_Integer and f.exp > 0:
        return _flatten(f.base) * int(f.exp)
    if isinstance(f, sp.Mul):
        out = []
        for g in f.args:
            out += _flatten(g)
        return out
    if isinstance(f, sp.Symbol) and not f.is_commutative:
        return [f]
    raise ValueError(f"unexpected factor {f!r}")


def _nc_terms(expr):
    expr = sp.expand(expr)
    terms = expr.args if isinstance(expr, sp.Add) else (expr,)
    out = []
    for t in terms:
        c, nc = t.args_cnc()
        coeff = sp.Mul(*c) if c else sp.Integer(1)
        factors = []
        for f in nc:
            factors += _flatten(f)
        out.append((coeff, factors))
    return out


def rewrite(expr, rules, max_passes=200):
    """Apply rules [(pattern_list, replacement_list), ...] until nothing changes."""
    for _ in range(max_passes):
        changed = False
        new_terms = []
        for coeff, fs in _nc_terms(expr):
            again = True
            while again:
                again = False
                for pat, rep in rules:
                    n = len(pat)
                    for i in range(len(fs) - n + 1):
                        if fs[i:i + n] == pat:
                            if rep == 0:
                                fs, coeff = [], sp.Integer(0)
                            else:
                                fs = fs[:i] + list(rep) + fs[i + n:]
                            again = changed = True
                            break
                    if again or coeff == 0:
                        break
            if coeff != 0:
                new_terms.append(coeff * (sp.Mul(*fs) if fs else sp.Integer(1)))
        expr = sp.expand(sp.Add(*new_terms)) if new_terms else sp.Integer(0)
        if not changed:
            return expr
    raise RuntimeError("rewriting did not terminate")


def is_zero(expr, rules):
    return rewrite(expr, rules) == 0
