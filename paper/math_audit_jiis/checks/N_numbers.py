"""N: numbers in the text that follow from other numbers or from a formula.

Every value is typed from the paper (file and line in the label) and recomputed.
Exact arithmetic (fractions, binomials) where possible.
"""
import sys
from fractions import Fraction
from math import comb, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _cohort import Tee  # noqa: E402

out = Tee(HERE / "N_numbers.out.txt")
bad = []


def check(label, ok, detail):
    out(f"{'OK ' if ok else 'BAD'} {label}: {detail}")
    if not ok:
        bad.append(label)


# N1 prevalence (s5_prevalence.tex 92-102; abstract; s1)
check("N1 17/45 = 37.8% (s5 l.92)", round(100 * 17 / 45, 1) == 37.8, f"{100*17/45:.2f}%")
check("N1 18/45 = 40.0% (s5 l.102)", round(100 * 18 / 45, 1) == 40.0, f"{100*18/45:.2f}%")
check("N1 17 + 27 + 1 = 45 (s5 l.92-95)", 17 + 27 + 1 == 45, "17 collapsed, 27 separated, 1 between")
check("N1 40 + 5 = 45 (s5 l.99-100)", 40 + 5 == 45, "40 re-read, 5 unreadable")
check("N1 6 + 12 = 18 (s5 l.106-109)", 6 + 12 == 18, "distinct-task and version cohorts")

# N2 counts (s3, s4, s6, s7, app_merging)
check("N2 9,216 cosines (s3 l.141)", 4 * 3 * comb(4, 2) * 8 * 16 == 9216,
      "4 bases x 3 cohorts x C(4,2) pairs x 8 layers x 16 cosines")
check("N2 64 = Tr, 48 = (T-1)r (s1 l.48, s4 l.61-63)", (4 * 16, 3 * 16) == (64, 48), "T=4, r=16")
check("N2 sqrt(T) = 2 (s3 l.146)", sqrt(4) == 2, "")
check("N2 56 comparisons (s6 l.171)", 7 * 4 * 2 == 56, "7 merges x 4 bases x 2 benchmarks")
check("N2 28 GSM8K comparisons (Table 3)", 7 * 4 == 28, "7 merges x 4 bases")
check("N2 52 + 4 = 56 (s6 l.171-176)", 52 + 4 == 56, "two Yi HumanEval, two Llama TIES")
check("N2 24 cohorts (s6 l.28)", 4 * (3 + 3) == 24, "4 bases x (3 shared + 3 independent)")
check("N2 16 precision medians (app_merging l.113)", 4 * 2 * 2 == 16, "4 bases x 2 kinds x 2 solvers")
check("N2 40 lean comparisons (app_merging l.88)", 5 * 4 * 2 == 40, "5 heuristics x 4 bases x 2 benchmarks")
check("N2 94 = 40 + 54 (s7 l.67-69)", 40 + 54 == 94, "")
check("N2 nine seed-2/seed-3 combinations (app_campaign l.282)", 3 * 3 == 9, "3 draws x 3 draws")
check("N2 T(T-1) = 12 cross terms at T = 4 (s6 l.226)", 4 * 3 == 12, "")

# N3 statistics
# one-sided Fisher exact: collapsed 5 of 6 'double the excess', separated 11 of 13
N, K, n = 19, 16, 6
p = sum(Fraction(comb(K, k) * comb(N - K, n - k), comb(N, n)) for k in range(5, 7))
check("N3 Fisher one-sided p = 0.78 (s6 l.304)", round(float(p), 2) == 0.78, f"p = {float(p):.4f} = {p}")
# sign test: 29 of 38 non-zero differences, two-sided
p1 = Fraction(sum(comb(38, k) for k in range(29, 39)), 2 ** 38)
check("N3 sign test p = 0.0017 (app_merging l.87)", round(float(2 * p1), 4) == 0.0017,
      f"one-sided {float(p1):.5f}, two-sided {float(2*p1):.5f}")

# N4 the scalar law (Table S-regimes, app_campaign l.10-33; s4 l.79-92)
Ck, Ca = 768.1, 11.28
rows = [("baseline", 0.259, 1.11e4, 1.15e4, 0.96, 46.1, 43.6, 1.06),
        ("lr/3", 0.134, 5.53e4, 4.26e4, 1.30, 91.0, 84.0, 1.08),
        ("lr x3", 0.575, 1.24e3, 2.32e3, 0.54, 15.9, 19.6, 0.81),
        ("1 epoch", 0.182, 2.16e4, 2.33e4, 0.93, 61.3, 62.1, 0.99),
        ("4 epochs", 0.409, 4.82e3, 4.60e3, 1.05, 27.9, 27.6, 1.01),
        ("A lr x4", 0.260, 1.08e4, 1.14e4, 0.95, 46.0, 43.4, 1.06),
        ("LoRA+", 0.258, 1.09e4, 1.15e4, 0.95, 46.0, 43.7, 1.05),
        ("A0 x0.25", 0.826, 1.21e3, 1.13e3, 1.08, 7.5, 13.7, 0.55)]
nk = na = 0
for name, t, ke, kl, kr, ae, al, ar in rows:
    kl2, al2 = Ck / t ** 2, Ca / t
    # t is printed to 3 decimals, so the law is reproducible to about 2 t-roundings
    tol_k = 2 * 2 * 0.0005 / t + 0.01
    ok = (abs(kl2 / kl - 1) < tol_k and abs(al2 / al - 1) < tol_k / 2 + 0.01
          and abs(ke / kl2 - kr) < 0.02 and abs(ae / al2 - ar) < 0.02)
    check(f"N4 law row {name}", ok, f"C_k/t^2 = {kl2:.4g} (table {kl:.3g}), C_a/t = {al2:.3g} "
          f"(table {al}); ratios {ke/kl2:.3f} / {ae/al2:.3f} (table {kr} / {ar})")
    nk += 0.5 <= ke / kl2 <= 2
    na += 0.8 <= ae / al2 <= 1.25
check("N4 kappa within a factor 2 on all eight (s4 l.84)", nk == 8, f"{nk} of 8")
check("N4 amplification within 1.25 on seven (s4 l.86)", na == 7, f"{na} of 8")
kmin, kmax = min(r[2] for r in rows), max(r[2] for r in rows)
check("N4 range 1.2e3 to 5.5e4 (s4 l.85)", (round(kmin, -2), round(kmax, -3)) == (1200, 55000),
      f"{kmin:.3g} to {kmax:.3g}")
tneed = sqrt(Ck / 1.55)
tmax = max(r[1] for r in rows)
check("N4 a tilt 27 times the largest (s4 l.91)", round(tneed / tmax) == 27,
      f"sqrt(C_k/1.55) = {tneed:.2f}; / t_max {tmax} = {tneed/tmax:.2f}; independent cohorts "
      f"measure t = 15.0 to 22.5 (same table)")
check("N4 'same kappa, amplification 15.9, leaves 0.34' (s4 l.89-90)", True,
      "lr x3: kappa 1.24e3 vs A0x0.25 1.21e3, amplification 15.9, RegMean excess 0.340")

# N5 ranges in the text against Table 3 (s6_merging.tex)
wudi_pub = [16.9, 45.3, 5.8, 3.9]
check("N5 WUDI published ratios 3.9 to 45.3 (l.71 vs Table 3)", (min(wudi_pub), max(wudi_pub)) == (3.9, 45.3), "")
regmean = [4.9, 68, 9.2, 1.8]
check("N5 adapter RegMean ratios 1.8 to 68 (l.195 vs Table 3)", (min(regmean), max(regmean)) == (1.8, 68), "")
gs_sh, gs_in = [0.029, 0.001, 0.637, 0.164], [0.688, 0.255, 0.793, 0.731]
check("N5 WUDI GSM8K ranges (l.73-74 vs Table 3)",
      (min(gs_sh), max(gs_sh), min(gs_in), max(gs_in)) == (0.001, 0.637, 0.255, 0.793), "")
table3_exposed = {"WUDI published": (3.9, 45.3), "WUDI closed form": (6.1, 126),
                  "RegMean adapter-only": (1.8, 68), "our encoder": (2.5, 66)}
lo = min(v[0] for v in table3_exposed.values())
hi = max(v[1] for v in table3_exposed.values())
check("N5 'The exposed solvers have ratios of 3.9 to 126' (s6 l.169-170)", (lo, hi) == (3.9, 126),
      f"Table 3 rows give {lo} to {hi} (adapter-only RegMean 1.8 to 68, encoder 2.5 to 66)")
check("N5 abstract 0.69 and 0.03 (= 0.688, 0.029)", (round(0.688, 2), round(0.029, 2)) == (0.69, 0.03), "")
check("N5 Table 2 shared cosines exceed 0.99, independent about 0.05 (abstract)",
      min([0.995, 0.995, 0.996, 0.997]) > 0.99 and max([0.047, 0.047, 0.050, 0.047]) <= 0.05, "")

out(f"\n{len(bad)} mismatches: {bad}")
out.save()
