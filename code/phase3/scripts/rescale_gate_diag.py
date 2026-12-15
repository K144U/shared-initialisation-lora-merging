"""Diagnose the c = 1 reproduction gate of prereg_rescale: compare per-example
NLL at c = 1 between the second evaluation and the rescale run. Reads only c = 1."""
import json, sys
from pathlib import Path
sys.path.insert(0, "code/phase3")
from eval.twosided_select import TEST, excess, worst
R = Path("results/phase3")
B = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
C = ["seed1", "seed2", "seed3", "indep1", "indep2", "indep3"]
RULES = ["wudi_pub", "wudi_cf", "regmean_1e-6", "fw_dare_ties"]
ov = json.loads(Path("data/twosided_eval.json").read_text())["overlap"]
print(f"{'unit':20s} {'rule':13s} {'gate':>7s} {'worst':>7s} {'n_ex':>5s} {'n_diff':>6s} {'max|d|/tok':>10s} {'diag_eq':>7s} old_job/gpu new_job/gpu")
for b in B:
    for c in C:
        own = json.loads((R / "twosided" / f"{b}__{c}" / "refs.json").read_text())["own_nll"]
        for r in RULES:
            o = json.loads((R / "twosided" / f"{b}__{c}" / f"{r}.json").read_text())
            n = json.loads((R / "rescale" / f"{b}__{c}" / f"{r}.json").read_text())
            vo = o["nll"]["1"]; vn = {float(k): v for k, v in n["nll"].items()}[1.0]
            wo = worst(excess(vo, own, ov, TEST)); wn = worst(excess(vn, own, ov, TEST))
            ne = nd = 0; mx = 0.0
            for t in vo:
                for a, z in zip(vo[t], vn[t]):
                    ne += 1
                    if a["n"] != z["n"] or a["nll_sum"] != z["nll_sum"]:
                        nd += 1
                        if a["n"]:
                            mx = max(mx, abs(a["nll_sum"] - z["nll_sum"]) / a["n"])
            deq = o.get("merge_diagnostics") == n.get("merge_diagnostics")
            print(f"{b+'__'+c:20s} {r:13s} {abs(wn-wo):7.4f} {wo:7.3f} {ne:5d} {nd:6d} {mx:10.4f} {str(deq):>7s} "
                  f"{o['meta']['pbs_jobid'].split('.')[0]}/{o['meta']['cuda_visible_devices']} "
                  f"{n['meta']['pbs_jobid'].split('.')[0]}/{n['meta']['cuda_visible_devices']}", flush=True)
