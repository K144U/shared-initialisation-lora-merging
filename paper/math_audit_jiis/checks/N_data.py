"""N_data: numbers in the text checked against the project's own result files.

These are data-derived numbers: the check is that the text reports what the
stored results say, not that the data are right.
  results/phase3/campaign_2026-09/drift_theory.json        (s4 l.64-76)
  results/phase3/campaign_2026-09/new_cohorts_summary.json (s4 l.64-67, T and r sweep)
  results/phase3/campaign_2026-09/public_merge_selection.json (s5 l.92-95, first read)
  results/phase3/campaign_2026-10/prevalence_maxpair.json  (s5 l.98-102, re-read)
"""
import json
import statistics as st
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from _cohort import Tee  # noqa: E402

out = Tee(HERE / "N_data.out.txt")
bad = []


def check(label, ok, detail):
    out(f"{'OK ' if ok else 'BAD'} {label}: {detail}")
    if not ok:
        bad.append(label)


R = ROOT / "results/phase3"
dt = json.loads((R / "campaign_2026-09/drift_theory.json").read_text())
nc = json.loads((R / "campaign_2026-09/new_cohorts_summary.json").read_text())

# D1 the 21 predicted/exact ratios of panel (d), collected as paper/nc/make_figures.py does
ratios = ([v["kappa_ratio"] for v in dt["checkpoints"].values()]
          + [v["kappa_ratio"] for v in dt["pt4"].values()]
          + [v["kappa_ratio"] for k, v in nc["R"]["geometry"].items() if "seed" in k])
check("D1 21 configurations (s4 l.64)", len(ratios) == 21, f"{len(ratios)}")
check("D1 ratio between 0.9990 and 1.0005 (s4 l.66-67)",
      (round(min(ratios), 4), round(max(ratios), 4)) == (0.9990, 1.0005),
      f"{min(ratios):.6f} to {max(ratios):.6f}")

# D2 the dial
ks, as_ = dt["dial"]["kappa_slope"], dt["dial"]["amp_slope"]
check("D2 slopes -2.00 and -1.01, inside [-2.2,-1.8] and [-1.2,-0.8] (s4 l.71-74)",
      round(ks, 2) == -2.00 and round(as_, 2) == -1.01 and -2.2 <= ks <= -1.8 and -1.2 <= as_ <= -0.8,
      f"{ks:.5f}, {as_:.5f}; five factors {sorted(dt['dial']['points'])}")

# D3 training checkpoints
cp = [dt["checkpoints"][k] for k in sorted(dt["checkpoints"], key=int)]
check("D3 kappa 2.7e4 -> 1.1e4, amplification 61 -> 44 (s4 l.75-77)",
      (round(cp[0]["kappa_exact"], -3), round(cp[-1]["kappa_exact"], -3),
       round(cp[0]["amp_exact"]), round(cp[-1]["amp_exact"])) == (27000, 11000, 61, 44),
      f"{cp[0]['kappa_exact']:.0f} -> {cp[-1]['kappa_exact']:.0f}; "
      f"{cp[0]['amp_exact']:.2f} -> {cp[-1]['amp_exact']:.2f}")

# D4 first read (pooled median)
sel = json.loads((R / "campaign_2026-09/public_merge_selection.json").read_text())
mp = json.loads((R / "campaign_2026-10/prevalence_maxpair.json").read_text())
names45 = {f"{c['namespace']}__{c['base_model'].replace('/', '--')}" for c in mp["cohorts"]}
sel45 = [s for s in sel if s["cohort"] in names45]
extra = [s["cohort"] for s in sel if s["cohort"] not in names45]
out(f"   selection file: {len(sel)} records, {len(sel45)} match the 45 of the re-read; "
    f"not in the 45: {extra}")
reg = Counter(s["regime"] for s in sel45)
sepcos = [s["cos"] for s in sel45 if s["regime"] == "separated"]
mid = [s["cos"] for s in sel45 if s["regime"] not in ("collapsed", "separated")]
check("D4 17 collapsed, 27 separated, 1 between, of 45 (s5 l.92-95)",
      (len(sel45), reg["collapsed"], reg["separated"], len(mid)) == (45, 17, 27, 1), f"{dict(reg)}")
check("D4 separated median cosine 0.076; the one between at 0.868 (s5 l.94-95)",
      round(st.median(sepcos), 3) == 0.076 and [round(x, 3) for x in mid] == [0.868],
      f"{st.median(sepcos):.4f}; {[round(x, 4) for x in mid]}")

# D5 re-read under the maximum pair
rd = [c for c in mp["cohorts"] if "status_max_pair" in c]
gone = [c for c in mp["cohorts"] if "status_max_pair" not in c]
err = max(abs(c["pooled_median"] - c["stored_median"]) for c in rd)
first = {s["cohort"]: s["regime"] for s in sel45}
lab = {"COLLAPSED": "collapsed", "SEPARATED": "separated", "INTERMEDIATE": "between"}
tr = Counter((first[f"{c['namespace']}__{c['base_model'].replace('/', '--')}"],
              lab[c["status_max_pair"]]) for c in rd)
gone_first = Counter(first[f"{c['namespace']}__{c['base_model'].replace('/', '--')}"] for c in gone)
check("D5 five unreadable, 40 reproduced within 0.003 (s5 l.99-100)",
      (len(gone), len(rd)) == (5, 40) and err < 0.003, f"{len(gone)}, {len(rd)}, max |diff| {err:.5f}")
out(f"   transitions first read -> max pair, on the 40: {dict(tr)}; the 5 unreadable were {dict(gone_first)}")
n_coll = sum(v for (a, b), v in tr.items() if b == "collapsed") + gone_first["collapsed"]
left = sum(v for (a, b), v in tr.items() if a == "collapsed" and b != "collapsed")
check("D5 one more collapsed, one indeterminate, none left the class; 18 of 45 (s5 l.100-102)",
      n_coll == 18 and left == 0, f"{n_coll} of 45 = {100*n_coll/45:.1f}% (the unreadable keep their first class)")

out(f"\n{len(bad)} mismatches: {bad}")
out.save()
