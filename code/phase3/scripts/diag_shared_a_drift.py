# Exploratory, written 2026-12-06 AFTER the two-sided analysis (notes/twosided_results_2026-12-06.md).
# Usage: python diag_shared_a_drift.py artifacts/lora <base>
# Post hoc diagnosis of F1 (not registered): do "shared" A factors stay identical after training,
# and how far is PEFT linear (w=1/T^2) from the mean merge in weight space?
import sys, torch, re
from safetensors.torch import load_file
root, base = sys.argv[1], sys.argv[2]
tasks = ["alpaca", "gsm8k", "magicoder", "flores"]
for coh in ["seed1", "indep1"]:
    sd = [load_file(f"{root}/{base}/{t}/{coh}/adapter_model.safetensors") for t in tasks]
    keys = sorted(k for k in sd[0] if "lora_A" in k)
    keys = keys[:: max(1, len(keys) // 24)]
    drift, err = [], []
    for k in keys:
        A = [s[k].float() for s in sd]; Bk = k.replace("lora_A", "lora_B")
        Bm = [s[Bk].float() for s in sd]
        Ab = sum(A) / 4
        drift.append(sum((a - Ab).norm() for a in A) / sum(a.norm() for a in A))
        mean = sum(b @ a for a, b in zip(A, Bm)) / 4
        lin = (sum(Bm) @ sum(A)) / 16
        err.append(((lin - mean).norm() / mean.norm()).item())
    drift = torch.stack(drift)
    print(f"{base:11s} {coh:7s} A spread (rel) median {drift.median():.3f}  |  PEFT linear vs mean, rel. weight error median {sorted(err)[len(err)//2]:.3f}  max {max(err):.3f}")
