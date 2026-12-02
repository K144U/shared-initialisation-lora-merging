"""Merges kept at full rank and applied to the layer output directly.

notes/prereg_twosided_2026-12-02.md. WUDI as published returns a dense update;
every other cell of this project truncates the merge to the adapter rank. Here
the update tau (out x in) is added by a forward hook on the LoRA-wrapped layer,
base(x) + x tau^T, with every adapter disabled, so nothing is truncated and the
base weights are not rounded.
"""
from __future__ import annotations

import contextlib

import torch
import torch.nn.functional as F

from ._diag import diag_layers, mechanism_diag
from .wudi import _factors, wudi_adam, wudi_closed


def dense_updates(view, adapter_names, rule, dtype=torch.bfloat16,
                  iters=300, lr=1e-5, omega=1e-6):
    """{layer: tau}, diagnostics. rule: mean | sum | wudi_adam | wudi_closed."""
    names = view.layer_names()
    sampled = set(diag_layers(names))
    out, diag = {}, {}
    n = len(adapter_names)
    for layer in names:
        factors = [_factors(view, a, layer) for a in adapter_names]
        deltas = [b @ a for a, b in factors]
        l0 = l1 = None
        if rule in ("mean", "sum"):
            tau = sum(deltas) / (n if rule == "mean" else 1)
        elif rule == "wudi_adam":
            with torch.enable_grad():
                tau, l0, l1 = wudi_adam(deltas, iters=iters, lr=lr, factors=factors)
        elif rule == "wudi_closed":
            tau, l0, l1 = wudi_closed(deltas, omega=omega)
        else:
            raise ValueError(f"unknown dense rule {rule!r}")
        entry = {"loss_at_sum": l0, "loss_final": l1}
        if layer in sampled:
            entry.update(mechanism_diag(view, adapter_names, layer, tau, deltas))
        diag[layer] = entry
        out[layer] = tau.to(dtype)
        del tau, deltas, factors
    return out, diag


@contextlib.contextmanager
def applied(view, updates):
    """Run the model as base + updates, all adapters off."""
    handles = []
    for name, mod in view._layers.items():
        tau = updates[name]

        def hook(module, args, output, tau=tau):
            return output + F.linear(args[0].to(tau.dtype), tau).to(output.dtype)
        handles.append(mod.register_forward_hook(hook))
    try:
        with view.pmodel.disable_adapter():
            yield
    finally:
        for h in handles:
            h.remove()
