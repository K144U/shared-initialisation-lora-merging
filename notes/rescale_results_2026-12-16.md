# prereg_rescale: results (run 2, analysed 2026-12-16)

The registration is `notes/prereg_rescale_2026-12-15.md` (rules `c465958`, generator `617a4f9`). Run 2 follows the 2026-12-16 deviation (`5679e49`, code `70c822c`): a fresh merge before every scale.

## Run record

- 24 units (4 bases x 3 shared + 3 independent cohorts), each scoring 4 rules at c in {1/16, 1/8, 1/4, 1/2, 1}.
  - GPU jobs 19885-19892, 02:20 to 10:19.
  - Analyzer: workq job 19911.
- Every result was written by code commit `70c822c`.
- **Reproduction gate passed.** The largest |difference| at c = 1 from the second evaluation is **0.00000 nats** over all 96 (unit, rule) pairs. The tolerance is 0.01.
- **Repeat merges.** All 96 results record 6 merges, and in every one the merge diagnostics and the PEFT weight are identical across the 6.
- **Files.**
  - `results/phase3/rescale/` (96 JSON + 24 `_DONE`)
  - `results/phase3/rescale_summary.json`
  - `results/phase3/rescale_analyze.txt`
- Run 1 is in `rescale_run1` on the cluster, unread, as the deviation says.

## Analyzer output

The excess and the selected scale are worst-task NLL excess in nats, mean over three cohorts of each kind. GSM8K is at the selected c.

| base | rule | shared | indep | ratio | ratio at c=1 | GSM8K sh / ind | selected c, shared / indep |
|---|---|---|---|---|---|---|---|
| Llama | wudi_pub | 0.2537 | 0.0706 | 3.59 | 14.71 | 0.704 / 0.694 | .5 .5 .25 / 1 1 1 |
| Llama | wudi_cf | 0.0931 | 0.0704 | 1.32 | 31.81 | 0.716 / 0.703 | .25 .25 .5 / 1 1 1 |
| Llama | regmean_1e-6 | 0.1014 | 0.0704 | 1.44 | 4.89 | 0.737 / 0.701 | .5 .5 .5 / 1 1 1 |
| Llama | fw_dare_ties | 0.1058 | 0.0979 | 1.08 | 4.17 | 0.636 / 0.662 | .5 .5 .5 / 1 1 1 |
| Mistral | wudi_pub | 0.0542 | 0.0608 | 0.89 | 46.24 | 0.413 / 0.495 | .25 .25 .25 / .5 .5 .5 |
| Mistral | wudi_cf | 0.0715 | 0.0608 | 1.18 | 57.30 | 0.493 / 0.497 | .25 .125 .125 / .5 .5 .5 |
| Mistral | regmean_1e-6 | 0.1487 | 0.0608 | 2.45 | 68.40 | 0.461 / 0.495 | .25 .125 .25 / .5 .5 .5 |
| Mistral | fw_dare_ties | 0.0850 | 0.1063 | 0.80 | 7.77 | 0.402 / 0.400 | .25 .25 .25 / .5 .5 .5 |
| Qwen | wudi_pub | 0.0094 | 0.0131 | 0.72 | 5.81 | 0.795 / 0.832 | .5 .5 .5 / .5 .5 .5 |
| Qwen | wudi_cf | 0.0163 | 0.0135 | 1.21 | 92.22 | 0.835 / 0.827 | .25 .25 .25 / .5 .5 .5 |
| Qwen | regmean_1e-6 | 0.1187 | 0.0135 | 8.79 | 9.18 | 0.798 / 0.823 | .5 .5 .25 / .5 .5 .5 |
| Qwen | fw_dare_ties | 0.0498 | 0.0321 | 1.55 | 5.77 | 0.787 / 0.781 | .5 .5 .5 / 1 1 1 |
| Yi | wudi_pub | 0.0389 | 0.0381 | 1.02 | 3.92 | 0.813 / 0.803 | .25 .25 .25 / .5 .5 .5 |
| Yi | wudi_cf | 0.0365 | 0.0385 | 0.95 | 4.36 | 0.801 / 0.802 | .25 .25 .25 / .5 .5 .5 |
| Yi | regmean_1e-6 | 0.0436 | 0.0384 | 1.14 | 1.82 | 0.783 / 0.801 | .5 .5 .5 / .5 .5 .5 |
| Yi | fw_dare_ties | 0.0622 | 0.0557 | 1.12 | 5.31 | 0.794 / 0.807 | .25 .25 .25 / .5 .5 .5 |

Averaging at its selected c (second evaluation), shared / independent:
- Llama 0.0993 / 0.0852
- Mistral 0.0658 / 0.0624
- Qwen 0.0160 / 0.0151
- Yi 0.0506 / 0.0459

## Decisions

- **R1 (published WUDI not repaired): FAILS.**
  - The ratio is >= 2 only on Llama (3.59).
  - The GSM8K gap is >= 10 points on no base. Shared minus independent is +1.0, -8.2, -3.7 and +1.0 points.
- **R2 (WUDI closed form not repaired): FAILS.** The ratio is >= 2 on no base.
- **R3 (adapter-only RegMean not repaired): FAILS.** The ratio is >= 2 on Mistral (2.45) and Qwen (8.79) only.
- **R4 (`dare_ties` repaired by size): HOLDS.**
  - The selected c is below 1 on every shared cohort.
  - The ratio is < 2 on Llama, Qwen and Yi.
- **R5 (`dare_ties` on Mistral is size): HOLDS.**
  - The selected c is below 1 on all six cohorts.
  - The excess is within 0.05 nats of averaging on both kinds.

## What the registered branches require

- **R1 fails on Mistral, Qwen and Yi** (ratio), and on all four bases by the GSM8K criterion. On those bases a downscale selected on held-out data repairs published WUDI. The paper:
  - names the bases and gives the selected scales;
  - restates the lead result as failing *at the published scale*;
  - has Section 7.1 advise tuning WUDI's scale on held-out data.
- **R2 and R3 fail.**
  - The paper says a scale repairs the solver where it does: closed form on all four bases, RegMean on Llama and Yi.
  - The mechanism text is narrowed to the bases where it does not: RegMean on Mistral and Qwen.
- **R4 holds.** The size reading of Section 6.6 passes a registered test.
- **R5 holds.** Mistral's `dare_ties` failure moves out of the unexplained results.

## Observations outside the registered decisions (exploratory, label them so)

- **Shared cohorts select a smaller scale.** The mean selected scale is smaller on shared cohorts than on independent ones in 14 of 16 (base, rule) pairs; in the other 2 (Qwen wudi_pub, Yi regmean) it is the same. For Qwen regmean only one of the three shared cohorts selected a smaller scale. On independent cohorts WUDI and the closed form keep c = 1 on Llama, and select 1/2 on the other three bases.
- **Ratios at c = 1** (3.9 to 92) are those of the second evaluation, so the collapse still breaks these merges at the published scale.
- **Rescaled published WUDI against averaging on shared cohorts.**
  - Rescaled published WUDI is below averaging's excess on Mistral (0.054 vs 0.066), Qwen (0.009 vs 0.016) and Yi (0.039 vs 0.051).
  - It is above it on Llama (0.254 vs 0.099).
  - The two are not selected on the same data in the same run, so no comparison claim without a test.
- **The selected scale needs held-out data**, which the "pre-merge diagnostic from the weight files alone" framing does not assume. Whether the collapse statistic predicts the needed scale is not tested here.
