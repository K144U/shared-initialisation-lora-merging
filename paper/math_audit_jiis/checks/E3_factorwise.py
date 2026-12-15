"""E3: factor-wise merges (s6_merging.tex lines 220-230 and 249-252).

S1  PEFT linear with uniform weight w returns w s (sum_i B_i)(sum_j A_j)
    [run through PEFT's own add_weighted_adapter, local PEFT 0.18.1; the linear
    path is the same code in 0.19.1, see peft_0.19.1_excerpts.txt]
S2  LoraHub with coefficient c is the same rule with w = c^2       [exact]
S3  identical A_t: the rule is the mean merge at w = 1/T^2          [exact]
S4  independent A_t: T(T-1) cross terms B_i A_j, i != j            [exact count]
S5  PEFT's DARE rescaling divides each factor by the density, so the product is
    divided by density^2 (0.19.1 source); in 0.18.1 the rescale is a no-op
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cohort import Tee  # noqa: E402

import sympy as sp  # noqa: E402

out = Tee(HERE / "E3_factorwise.out.txt")

# ---------------------------------------------------------------- S1 via PEFT
try:
    import peft
    import torch
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(10, 7, bias=False)

        def forward(self, x):
            return self.lin(x)

    T, r, alpha = 3, 2, 8                         # LoRA scaling s = alpha / r = 4
    cfg = LoraConfig(r=r, lora_alpha=alpha, target_modules=["lin"], init_lora_weights=False)
    model = get_peft_model(Net(), cfg, adapter_name="t0")
    for t in range(1, T):
        model.add_adapter(f"t{t}", cfg)
    names = [f"t{t}" for t in range(T)]
    lin = model.base_model.model.lin
    for n in names:
        torch.nn.init.normal_(lin.lora_A[n].weight)
        torch.nn.init.normal_(lin.lora_B[n].weight)
    s = lin.scaling["t0"]
    for w in (1.0 / T ** 2, 0.25, 1.0):
        tag = f"m{w:g}".replace(".", "_")
        model.add_weighted_adapter(names, [w] * T, tag, combination_type="linear")
        got = lin.lora_B[tag].weight @ lin.lora_A[tag].weight * lin.scaling[tag]
        SB = sum(lin.lora_B[n].weight for n in names)
        SA = sum(lin.lora_A[n].weight for n in names)
        want = w * s * SB @ SA
        err = float((got - want).norm() / want.norm())
        out(f"S1 PEFT {peft.__version__} linear, w={w:.4f}, s={s}: "
            f"||merged - w s (sum B)(sum A)|| / ||.|| = {err:.1e}; merged scaling {lin.scaling[tag]}")
        assert err < 1e-6
except ImportError as e:            # pragma: no cover
    out("S1 not run:", e)

# ---------------------------------------------------------------- S2-S4 exact
for T in range(2, 7):
    Bs = sp.symbols(" ".join(f"B{i}" for i in range(T)), commutative=False)
    As = sp.symbols(" ".join(f"A{i}" for i in range(T)), commutative=False)
    w, c, s = sp.symbols("w c s", positive=True)
    peft_lin = w * s * sum(Bs) * sum(As)
    lorahub = s * (c * sum(Bs)) * (c * sum(As))
    s2 = sp.expand(lorahub - peft_lin.subs(w, c ** 2))
    A = sp.Symbol("A", commutative=False)
    same_A = sp.expand(peft_lin.subs({a: A for a in As}).subs(w, sp.Rational(1, T ** 2)))
    mean = sp.expand(s * sum(B * A for B in Bs) / T)
    s3 = sp.expand(same_A - mean)
    terms = sp.expand(sum(Bs) * sum(As)).args
    cross = [t for t in terms if t.args[0].name[1:] != t.args[1].name[1:]]
    out(f"S2 T={T}: LoraHub - PEFT(w=c^2) = {s2};  S3: identical A at w=1/T^2 minus mean = {s3};  "
        f"S4: {len(cross)} cross terms (T(T-1) = {T*(T-1)})")
    assert s2 == 0 and s3 == 0 and len(cross) == T * (T - 1)

# ---------------------------------------------------------------- S5 source
src19 = (HERE / "peft_0.19.1_excerpts.txt").read_text(encoding="utf-8")
src18 = (HERE / "peft_0.18.1_random_pruning.txt").read_text(encoding="utf-8")
ok19 = "pruned_tensor = pruned_tensor / density" in src19 and "lora_deltas = [lora_A_deltas, lora_B_deltas]" in src19
noop18 = "torch.div(input=pruned_tensor, other=density)" in src18 and "pruned_tensor = torch.div" not in src18
out(f"S5 PEFT 0.19.1 divides each pruned factor by the density and applies the same "
    f"routine to the A and the B factors: {ok19}")
out(f"S5 PEFT 0.18.1 computes torch.div(...) and discards the result (rescale is a no-op): {noop18}")
assert ok19 and noop18
out.save()
