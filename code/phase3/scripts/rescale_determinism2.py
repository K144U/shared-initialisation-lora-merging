"""Gate diagnosis, part 2 (not a registered cell; writes nothing under results/).
Does a scoring pass change any weight, or only the numbers? And is a fresh merge
scored once at c = 1/2 reproducible? Prints identity counts and c = 1 values only."""
import json, sys
import torch
sys.path.insert(0, "code/phase3")
import eval.run_cohort_cell as rcc
from eval.twosided_select import TEST, excess, worst
from merging.registry import REGISTRY

b, c, tag = sys.argv[1], sys.argv[2], sys.argv[3]
own = json.loads((rcc.ROOT / "results/phase3/twosided" / f"{b}__{c}" / "refs.json").read_text())["own_nll"]
u = rcc.Unit(b, c)
L = list(u.view._layers.values())


def merge():
    torch.manual_seed(rcc.SEED); torch.cuda.manual_seed_all(rcc.SEED)
    method, kw, _ = rcc.PRODUCT[tag]
    REGISTRY[method](u.view, u.names, [1.0 / len(u.names)] * len(u.names), rcc.MERGED, **kw)
    u.model.set_adapter(rcc.MERGED)


def drop():
    u.set_scale(1); u.model.set_adapter(u.names[0]); u.model.delete_adapter(rcc.MERGED)


@torch.no_grad()
def sums():
    return [float(p.double().sum()) for p in u.model.parameters()]


def same(x, y):
    return sum(p == q for t in x for p, q in zip(x[t], y[t]))


def w(x):
    return worst(excess(x, own, u.overlap, TEST))


merge(); u.set_scale(1)
m = L[0]
print("merged A", m.lora_A[rcc.MERGED].weight.dtype, m.lora_A[rcc.MERGED].weight.device,
      "own A", m.lora_A[u.names[0]].weight.dtype, "base", m.base_layer.weight.dtype,
      "n params", len(sums()), "torch", torch.__version__, flush=True)
P0 = sums(); a1 = u.nll(); P1 = sums(); a2 = u.nll(); P2 = sums()
torch.cuda.synchronize(); torch.cuda.empty_cache(); a3 = u.nll()
print(f"{b}/{c} {tag}: worst excess c=1 pass1 {w(a1):.4f} pass2 {w(a2):.4f} pass3(after empty_cache) {w(a3):.4f}", flush=True)
print("  pass1 vs pass2 identical examples", same(a1, a2), "/ 4000; pass1 vs pass3", same(a1, a3), flush=True)
print("  parameters changed by pass1:", sum(x != y for x, y in zip(P0, P1)),
      " by pass2:", sum(x != y for x, y in zip(P1, P2)), "of", len(P0), flush=True)
drop(); merge(); u.set_scale(0.5); h1 = u.nll()
drop(); merge(); u.set_scale(0.5); h2 = u.nll()
print("  c=1/2, two fresh merges scored once each: identical examples", same(h1, h2), "/ 4000", flush=True)
drop(); merge(); u.set_scale(1); a4 = u.nll()
print("  fresh merge at c=1 again vs pass1: identical examples", same(a1, a4), "/ 4000", flush=True)
