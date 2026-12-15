# prereg_rescale: why the reproduction gate failed (2026-12-15)

Governs nothing by itself. It records the diagnosis that
`notes/prereg_rescale_2026-12-15.md` asks for ("the cause is found and written
under Deviations before anything is read") and the Deviations entry proposed to
the user. Nothing below c = 1 has been analysed.

## The failure

First run: commit 617a4f9, PBS jobs 19797-19804, all 24 units and 96 rule files.
`analyze_rescale.py` (job 19856) stopped: at c = 1, 14 of 96 (unit, rule) pairs
differ from the second evaluation by more than 0.01 nats in the worst-task
excess on the test half.

| unit | rule | c = 1 now | second evaluation | difference |
|---|---|---|---|---|
| mistral_7b seed1 | wudi_pub | 8.5216 | 8.4998 | 0.0218 |
| mistral_7b seed1 | wudi_cf | 8.3336 | 8.3624 | 0.0288 |
| mistral_7b seed1 | regmean_1e-6 | 11.2846 | 11.2423 | 0.0423 |
| mistral_7b seed1 | fw_dare_ties | 6.3191 | 6.3894 | 0.0703 |
| mistral_7b seed2 | wudi_pub | 6.7027 | 6.7596 | 0.0569 |
| mistral_7b seed2 | wudi_cf | 8.1855 | 8.2095 | 0.0240 |
| mistral_7b seed2 | regmean_1e-6 | 10.5969 | 10.6080 | 0.0111 |
| mistral_7b seed2 | fw_dare_ties | 4.3620 | 4.3741 | 0.0121 |
| mistral_7b seed3 | wudi_pub | 7.5389 | 7.5210 | 0.0179 |
| mistral_7b seed3 | wudi_cf | 10.8013 | 10.7623 | 0.0390 |
| mistral_7b seed3 | regmean_1e-6 | 11.7608 | 11.7332 | 0.0276 |
| mistral_7b seed3 | fw_dare_ties | 7.0734 | 7.0550 | 0.0184 |
| mistral_7b indep2 | fw_dare_ties | 1.1740 | 1.1982 | 0.0242 |
| qwen25_7b seed3 | wudi_cf | 6.9084 | 7.0919 | 0.1835 |

The other 82 pairs pass, most within 0.002 nats. Every failure is on a merge
whose worst excess is between 1.2 and 11.8 nats.

## What was ruled out

- Code: `git diff a74dbc3 617a4f9` over `code/phase3/{eval,merging,utils,models}`
  adds only `run_rescale_cell.py`. Batching in `batched_nll` uses a fixed token
  budget.
- Environment: the conda env's site-packages were last modified 2026-12-02.
- Hardware: both runs used jiit-gpu01, whose eight cards are all A100-SXM4-80GB.
- Global numeric switches: nothing in the eval or merge path sets TF32, matmul
  precision, SDPA backends or deterministic modes.
- The merges: WUDI merge diagnostics are equal to full float precision in all
  48 WUDI pairs.
- Plain scoring: own-adapter NLLs in the `*fx` units of prereg_garg (run days
  later, other jobs) are bit-identical to the second evaluation's on all 1000
  examples of gsm8k, alpaca and magicoder, on all four bases.
- Process history: in the second evaluation, Yi indep2's `wudi_pub` ran first in
  a fresh process, as in the rescale run, and the two still differ.

Per-example comparison at c = 1 (script `code/phase3/scripts/rescale_gate_diag.py`,
workq job 19857): in all 96 pairs every one of the 4000 examples differs. On
healthy merges this averages to about 0.001 nats.

## The cause

Two GPU jobs, neither a registered cell, neither writing under `results/`
(scripts `rescale_determinism.py` and `rescale_determinism2.py` in
`code/phase3/scripts/`; logs `logs/orch/rscdiag__mistral_7b__seed1.log` and
`logs/orch/rscdiag2__mistral_7b__seed1.log` on the cluster).

Job 19858 merged exactly as `run_cohort_cell.run_rule` does and scored at c = 1:

| pair | same weights scored twice | after scoring another scale | delete and re-merge | vs second evaluation | vs rescale run |
|---|---|---|---|---|---|
| mistral seed1 fw_dare_ties | 0/4000 identical, 0.0029 | 0/4000, 0.0129 | 4000/4000, 0 | 4000/4000, 0 | 0/4000, 0.0703 |
| mistral seed1 regmean_1e-6 | 0/4000, 0.0242 | 0/4000, 0.0171 | 4000/4000, 0 | 4000/4000, 0 | 0/4000, 0.0423 |
| qwen seed3 wudi_cf | 0/4000, 0.0025 | 0/4000, 0.0626 | 4000/4000, 0 | 4000/4000, 0 | 0/4000, 0.1835 |

(identical examples out of 4000, then the difference in the gate quantity, in nats)

Job 19859 (mistral seed1 regmean_1e-6): three passes over the same weights gave
11.2423, 11.2181 and 11.2167. The float64 sums of all 1571 parameter tensors were
unchanged by each pass, so scoring changes no weight. Two fresh merges scored
once each at c = 1/2 were identical on 4000/4000 examples. The merged adapter is
float32 on the GPU; the base model is bfloat16.

So the merge is deterministic, and the first scoring after a merge is
bit-reproducible across processes and GPUs. Later scorings of the same merge in
the same process are not: they move every example by a little, enough to matter
only where the merge is badly broken. The second evaluation scored c = 1 first
after each merge. `run_rescale_cell.py` scored it fifth, after 1/16, 1/8, 1/4 and
1/2. The kernel-level mechanism was not identified; the behaviour above is what
the fix relies on.

Side note for the paper: in the second evaluation, scores at c = 2 and c = 4
(factor-wise rules and averaging) and the accuracies at the selected c came after
the first pass. They are reproducible to this level, not bit for bit. On the
merges the paper calls healthy that is about 0.001 nats. R5 compares against
averaging's excess at its selected c, which may be such a number; its margin is
0.05.

## Seen before the Deviations entry

- the c = 1 values in the table above;
- the selected scale printed in runner logs for these pairs: llama seed1
  wudi_pub 0.5, wudi_cf 0.25; llama indep1 wudi_cf 1; mistral seed1 wudi_pub
  0.25; qwen seed1 regmean_1e-6 0.5, fw_dare_ties 0.5; yi seed1 wudi_pub 0.25,
  wudi_cf 0.25, regmean_1e-6 0.5, fw_dare_ties 0.25;
- the smoke test's selections on 16 examples (not analysed).

No excess at c < 1, ratio, accuracy or decision has been seen.

## Deviations entry

The user chose the re-run on 2026-12-16. The entry as committed is in the
registration's Deviations section; it adds that the first smoke test moves to
`results/phase3/rescale_smoke_run1/` and that jobs prefer the least busy card.
The draft shown to the user was:

> **2026-12-15. Each scale is scored on a fresh merge.** The first run (commit
> 617a4f9, jobs 19797-19804) failed the reproduction gate on 14 of 96 pairs
> (largest 0.18 nats; all on merges with worst excess above 1 nat). Diagnosis in
> `notes/rescale_gate_diagnosis_2026-12-15.md`: the merge is deterministic and
> the first scoring after it reproduces the second evaluation bit for bit, but
> scoring the same merged weights again in the same process does not, although
> no parameter changes. The second evaluation scored c = 1 first; the runner
> scored it fifth. The runner now merges afresh, with the same calls, arguments
> and seeds, before scoring each scale and before the accuracy at the selected
> scale, so every number is a first pass. The gate, its tolerance, the
> predictions and the analyzer are unchanged. The first run's outputs move to
> `results/phase3/rescale_run1/` and are not read before the new run passes the
> gate. Seen before this entry: the c = 1 values and ten selected scales
> listed in the diagnosis note; no excess below c = 1, ratio or accuracy.
