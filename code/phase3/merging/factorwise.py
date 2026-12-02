"""Factor-wise LoRA merges: the A factors and the B factors are combined apart.

notes/prereg_twosided_2026-12-02.md. `merge_peft_factorwise` calls the installed
PEFT's own `add_weighted_adapter`, so a cell runs the library code and not a
copy of it. `factorwise_linear` is the closed form of PEFT's `linear` rule, and
`lorahub` that of LoraHub's get_final_weights (one coefficient on every key);
both exist for the tests, which pin the identity w = c^2 between the two.
"""
from __future__ import annotations

import math

import torch

RULES = ("linear", "ties", "dare_linear", "dare_ties", "magnitude_prune")
# Rules that already average the surviving entries over adapters.
AVERAGING = ("ties", "dare_ties")


def mean_equivalent_weight(rule: str, n: int) -> float:
    """Uniform PEFT weight at which n adapters with one common A give the mean
    merge: PEFT puts sqrt(w s) on A and on B, so `linear` returns
    w s (sum B)(sum A) = w s n (sum B) A, the mean for w = 1/n^2. The averaging
    rules divide both factors by the number of survivors, so w = 1."""
    if rule not in RULES:
        raise ValueError(f"unknown factor-wise rule {rule!r}")
    return 1.0 if rule in AVERAGING else 1.0 / n ** 2


def factorwise_linear(As, Bs, scalings, weights):
    """PEFT `linear`: (A, B) with sqrt(|w s|) on both factors, the sign on A."""
    A = sum(math.copysign(math.sqrt(abs(w * s)), w * s) * a
            for a, w, s in zip(As, weights, scalings))
    B = sum(math.sqrt(abs(w * s)) * b for b, w, s in zip(Bs, weights, scalings))
    return A, B


def lorahub(As, Bs, scaling, coeffs):
    """LoraHub: every key is summed with the same coefficient; the adapter's
    common scaling is applied at forward time, here folded into B."""
    A = sum(c * a for a, c in zip(As, coeffs))
    B = sum(c * b for b, c in zip(Bs, coeffs))
    return A, scaling * B


def merge_peft_factorwise(view, adapter_names, merged_name, rule,
                          density=None, seed=20260518):
    """Create `merged_name` with PEFT's own factor-wise rule at the
    mean-equivalent weight. Returns that weight."""
    w = mean_equivalent_weight(rule, len(adapter_names))
    torch.manual_seed(int(seed))          # dare_* draw their masks from torch's RNG
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    pm = view.pmodel
    if merged_name in pm.peft_config:
        pm.delete_adapter(merged_name)
    pm.base_model.add_weighted_adapter(
        adapters=list(adapter_names), weights=[w] * len(adapter_names),
        adapter_name=merged_name, combination_type=rule, density=density,
        majority_sign_method="total")
    return w
