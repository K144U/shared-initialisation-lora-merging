# Pre-registration: does scaling down repair the merges that fail on collapsed cohorts? (2026-12-15)

Written 2026-12-15, before any generator, runner or cell below exists. Governs
`code/phase3/eval/run_rescale_cell.py`, `code/phase3/scripts/gen_rescale.py`
and `code/phase3/scripts/analyze_rescale.py`, all to be committed after this
file. Nothing here has been run.

## Why

The reviewer audit of 2026-12-15 (`paper/jiis/reviewer-audit-2026-12-15.md`,
objection R3) asks the first question a reader will ask. The paper reports
that published WUDI's merged update is 8.6 to 12.5 times the norm of the mean
task update on shared cohorts. The exact interpolator is 43 to 64 times. PEFT's
`dare_ties` at weight 1 is 25 to 31 times on every cohort. In the second
evaluation (`prereg_twosided_2026-12-02.md`):
- the solvers and WUDI ran at c = 1 only;
- the factor-wise rules were offered c in {1, 2, 4}, never less than 1.

If a smaller scale repairs these merges, part of the failure is a scale
problem. The practical advice ("we found no repair for WUDI as published")
would then change.

## Design

Compute: `sanjay.g@CLUSTER-HOST`, tree `~/projects/rdmerge_v3`, launcher
`pbs_v3.sh`, as for the second evaluation. Nothing runs on, reads from or
writes to the student account.

**Cohorts.** All 24 cohorts of the second evaluation: 4 bases x (seed1, seed2,
seed3, indep1, indep2, indep3). No new training.

**Rules.** Each is merged exactly as in the second evaluation (`run_cohort_cell.py`,
same code path, seeds and truncation):

| tag | rule |
|---|---|
| `wudi_pub` | published WUDI, Adam lr 1e-5, 300 steps, rank 16 |
| `wudi_cf` | WUDI closed form, omega = 1e-6, rank 16 |
| `regmean_1e-6` | adapter-only RegMean, lambda = 1e-6, rank 16 |
| `fw_dare_ties` | PEFT `dare_ties`, weight 1, density 0.2 |

**Scales.** The merged adapter's scaling is set to c in {1/16, 1/8, 1/4, 1/2, 1},
as `run_cohort_cell.py` sets c.

**Selection and reporting.** These are the second evaluation's halves, overlap
mask and functions (`eval/twosided_select.py`):
- worst-task NLL excess over the cohort's own adapters at every c, on both halves;
- c is chosen on examples 500 to 999 (the selection half), with ties to the smaller c, as `select_scale` does;
- everything reported is computed on examples 0 to 499 (the test half);
- GSM8K (first 500 problems) and HumanEval (164) accuracy, 1024 new tokens, at the selected c only.

**References.** The base model's worst-task excess on the test half (c = 0) is
read from each unit's existing `refs.json`, so a reader can see whether a
rescaled merge does better than no merge.

**Reproduction check (a gate, not a prediction).** At c = 1 each rule must
reproduce its second-evaluation worst excess on the test half within 0.01 nats
for every cohort. If one does not, the analyzer stops and the cause is found
and written under Deviations before anything is read.

**Quantities.** For each rule, base and kind (shared or independent), the mean
over the three cohorts of the worst-task excess at each cohort's selected c
("the rescaled excess"). The ratio is shared over independent.

## Predictions

The diagnostics of the second evaluation point in two directions:
- WUDI's and the solvers' errors have a direction component. A quarter of WUDI's squared norm lies outside the row spaces of the A_t on shared cohorts, and the closed-form minimiser itself fails. So we predict that scaling does not repair them.
- The post-hoc reading of `dare_ties` in the paper's Section 6.6 is about size: the shared merge's component along the mean update is about 9 times the mean. So we predict that scaling down repairs it.

- **R1 (WUDI, published, not repaired).** The rescaled excess ratio is >= 2 on
  at least 3 of 4 bases. In addition, GSM8K at the selected c is at least 10
  points lower on shared than on independent cohorts (mean over three) on at
  least 3 of 4 bases.
- **R2 (WUDI, closed form, not repaired).** The rescaled excess ratio is >= 2 on
  at least 3 of 4 bases.
- **R3 (adapter-only RegMean, not repaired).** The rescaled excess ratio is >= 2
  on at least 3 of 4 bases. In the second evaluation the ratio at c = 1 was
  already below 2 on Yi (1.8).
- **R4 (`dare_ties`, repaired).** On the three bases where it failed only on
  shared cohorts (Llama, Qwen, Yi):
  - the selected c on every shared cohort is below 1;
  - the rescaled excess ratio is < 2 on at least 2 of the 3.
- **R5 (`dare_ties` on Mistral, size).** On Mistral, where it failed on both
  kinds:
  - the selected c is below 1 on all six cohorts;
  - the rescaled excess is at most 0.05 nats above averaging's excess at its selected c (second evaluation) on both kinds.

## Branches

- **R1 holds.** The paper says that scales from 1/16 to 1 were tried, selected
  on held-out data, and do not repair published WUDI on collapsed cohorts. "No
  repair found" stays.
- **R1 fails on a base** (ratio < 2, or the GSM8K gap < 10 points). On that base
  a tuned downscale repairs WUDI. The paper names the bases and gives the
  selected scales. On those bases it restates the lead result as failing at
  the published scale. Section 7.1 then advises tuning WUDI's scale on held-out
  data.
- **R2 or R3 fail.** As for R1, for the two probes. The paper says a scale
  repairs the solver where it does, and the mechanism text is narrowed to the
  bases where it does not.
- **R4 holds.** The size reading of Section 6.6 passes a registered test, and the
  paper says so.
- **R4 fails.** The size reading is not supported. The paper withdraws it and
  lists `dare_ties` among the unexplained results.
- **R5 holds.** Mistral's failure on both kinds is a matter of size; the paper
  moves it out of the unexplained results.
- **R5 fails.** It stays unexplained.

## Rules

- This file is committed before `gen_rescale.py`, `run_rescale_cell.py` and
  `analyze_rescale.py`. These are committed before any cell is submitted.
- The analyzer reports only when all 24 units exist and the reproduction gate
  passes. No threshold moves after this commit.
- A smoke test (one cohort, tiny data) may run first. Its outputs go to a
  separate directory and are not read by the analyzer.
- A deviation forced by the code or the cluster is written below with its date,
  before the cells it affects.

## Deviations

**2026-12-16. Each scale is scored on a fresh merge.** The first run (commit
617a4f9, jobs 19797-19804) failed the reproduction gate on 14 of 96 (unit, rule)
pairs, by up to 0.18 nats, all on merges whose worst excess is above 1 nat. The
diagnosis is in `notes/rescale_gate_diagnosis_2026-12-15.md`. The merge is
deterministic, and the first scoring after it reproduces the second evaluation
bit for bit. Scoring the same merged weights again in the same process does not,
although no parameter changes. The second evaluation scored c = 1 first after
each merge; `run_rescale_cell.py` scored it fifth. From the commit after this
one, the runner merges afresh, with the same calls, arguments and seeds, before
scoring each scale and again before the accuracy at the selected scale. Every
number is then the first pass over its own merge. The gate, its tolerance, the
predictions and `analyze_rescale.py` are unchanged. The first run's outputs move
to `results/phase3/rescale_run1/` and its smoke test to
`results/phase3/rescale_smoke_run1/`; they are not read before the new run
passes the gate. The jobs now prefer the least busy card
(`ORCH_PREFER_IDLE=1`); in the diagnosis, first-pass scores were identical
across cards. Seen before this entry: the c = 1 values and the ten selected
scales listed in the diagnosis note, and the smoke test's selections on 16
examples. No excess below c = 1, ratio, accuracy or decision has been seen.
