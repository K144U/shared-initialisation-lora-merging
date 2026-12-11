# Pre-registration: the co-author's review of the JIIS draft (2026-12-10)

Written 2026-12-11, before any adapter, generator, runner change or cell below
exists. Governs `code/phase3/scripts/gen_garg.py` (training configs, cohort
links, eval cells), `code/phase3/scripts/measure_garg.py` (geometry) and
`code/phase3/scripts/analyze_garg.py`, all committed after this file.

Prof. Garg's handwritten review raised four points. Two need compute and are
registered here:

- point 1: the WMT19 translation adapter did not learn (an unshuffled stream);
  retrain it with shuffling, or report it;
- point 3: the seed ablation and the training changes were run on one base
  model (Llama-3.1-8B); add a compact check on a second base.

Points 2 (adapters that do not beat their base) and 4 (why WUDI fails where it
fails) are text, from results that already exist.

Compute: `sanjay.g@CLUSTER-HOST`, tree `~/projects/rdmerge_v3`, launcher
`pbs_v3.sh`. Nothing runs on, reads from or writes to the student account.
Training jobs and the Part Q evaluation cells stream WMT19 from the Hub, so
they run with `HF_DATASETS_OFFLINE=0`; a probe job on 2026-12-11 (19161) reached the Hub
from jiit-gpu01.

All training uses the paper's configuration unless a part names a change:
r = 16, alpha = 32, dropout 0.05, q/k/v/o, 2 epochs, lr 5e-5, batch 8 x 4,
7500 examples.

---------------------------------------------------------------------------
## Part F: the translation adapter, fixed, on all four bases

Part T of `prereg_new_cohorts_2026-09-23.md` retrained the translation adapter
with `stream_shuffle_buffer: 50000` on Llama and Mistral, in `seed1` and
`indep1`. Its adapters are on a tree we no longer use, and it was evaluated
with the older harness. Here the same change is made on all four bases and the
fixed cohorts go through the current evaluation.

Training, 8 adapters. For each base in {Llama-3.1-8B, Mistral-7B, Qwen2.5-7B,
Yi-1.5-9B} and each arm:

- `seed1fx`: clone of `lora_seeds/<base>_flores_seed1.yaml` (seeds 1/1);
- `indep1fx`: clone of `lora_indep/<base>_flores_indep1.yaml` (seed 104, data
  20260518);

with `task.stream_shuffle_buffer: 50000` and nothing else changed. Llama and
Mistral are retrained, not copied, so all eight come from one code path; they
are new adapters with Part T's configuration.

Cohorts. `seed1fx` is the original `seed1` GSM8K, Alpaca and Magicoder adapters
plus the fixed translation adapter; `indep1fx` likewise from `indep1`. The
three unchanged adapters are linked, not copied.

Evaluation. Each of the 8 fixed cohorts is one full unit of
`run_cohort_cell.py`, identical to the units of `prereg_twosided_2026-12-02.md`
(same rules, scale grid, selection and test halves, overlap mask, 1024 new
tokens). Geometry by `measure_garg.py` (median principal cosine, as
Algorithm 1).

"Test half" below means evaluation examples 0 to 499, overlap removed, as in the
second evaluation. One cohort per arm, so the thresholds are fixed values, not
standard errors.

Predictions:

- **F1 (the fix works).** On all 8 fixed adapters, the adapter's own translation
  NLL on the test half is at least 5% (relative) below the base model's.
- **F2 (geometry).** Median principal cosine > 0.9 on all 4 `seed1fx` cohorts and
  < 0.1 on all 4 `indep1fx` cohorts.
- **F3 (the solver result).** Adapter-only RegMean at lambda = 1e-6, worst
  excess on the test half at c = 1: `seed1fx` >= 2 x `indep1fx` on all 4 bases.
- **F4 (the WUDI result).** Published WUDI at rank 16 scores at least 10 GSM8K
  points lower on `seed1fx` than on `indep1fx` on at least 3 of 4 bases.
- **F5 (the averaging null).** For the five product rules (mean, TIES, DARE,
  DARE+TIES, magnitude pruning) at their selected c, |worst excess `seed1fx` -
  worst excess `indep1fx`| < 0.02 nats in at least 16 of the 20 (rule, base)
  pairs.

Part T's second half of T1 (the fixed adapter is the best of the four at
translation) is not retested: it needs cross-task NLLs the unit does not
compute, and it already failed on two bases.

Branches:

- F1 fails on a base: the shuffled stream does not make the adapter learn on
  that base; the base is reported with its number and the paper's statement
  about the fix names the bases where it worked.
- F1 holds and F2 to F5 hold: the paper states that its conclusions hold with a
  translation adapter that learns, on all four bases, and cites these cohorts.
- Any of F2 to F5 fails: the untrained member was carrying that part of the
  result. That claim is narrowed to where it holds and the paper says so.

---------------------------------------------------------------------------
## Part Q: the seed ablation and two training changes on Qwen2.5-7B

Qwen2.5-7B is chosen because its architecture differs most from Llama's among
our bases (Mistral is a Llama-style model) and it trains fastest.

Training, 28 adapters, by the generator of `prereg_training_regimes_2026-10-19.md`
with the base swapped and nothing else changed: template
`lora_seeds/qwen25_7b_<task>_seed1.yaml`, data seed 20260518 in every cohort,
`A_0` saved, the four tasks (GSM8K, Alpaca, Magicoder, translation). The
translation member keeps its original (unshuffled) configuration, as in the
Llama ablation, so that only the base model differs from it.

| cohort | init seed | trainer seed | change |
|---|---|---|---|
| `s_sast` | 1 | 1 | none |
| `s_sait` | 1 | 101-104 | none |
| `s_iast` | 101-104 | 1 | none |
| `k_lr3` | 1 | 1 | lr x 3 |
| `k_amult4` | 1 | 1 | A's lr x 4 |
| `ki_lr3` | 101-104 | 101-104 | lr x 3 |
| `ki_amult4` | 101-104 | 101-104 | A's lr x 4 |

The fourth cell of the 2 x 2, `IA-IT`, is the existing Qwen `indep1` cohort
(seeds 101-104 / 101-104, data 20260518), as on Llama.

Evaluation: the cells of the Llama ablation with the base swapped
(`run_eval_cell.py`, plain loader, 1000 examples per task, seed 20260518):
adapter-only RegMean at 1e-6 and task arithmetic on `s_sast`, `s_sait`,
`s_iast` and `indep1`; RegMean at 1e-6 on the four `k`/`ki` cohorts. 12 cells.
Geometry: median principal cosine and kappa(Hbar) (median over the 8 sampled
layers), by the functions of `measure_regimes.py`.

Predictions (the Llama thresholds, unchanged):

- **Q1 (= S1).** Median cosine >= 0.9 for `s_sast` and `s_sait`; <= 0.5 for
  `s_iast`.
- **Q2 (= S2).** kappa(Hbar) of each shared-init cohort (`s_sast`, `s_sait`) >= 10 x
  that of each independent-init cohort (`s_iast`, `indep1`).
- **Q3 (= S3).** RegMean(1e-6) worst excess of each shared-init cohort >= 2 x,
  and at least 0.01 nats above, each independent-init cohort's.
- **Q4 (= S4).** Task arithmetic's worst excess varies by < 0.01 nats across the
  four cohorts of the 2 x 2.
- **Q5 (= K1).** Median cosine >= 0.9 on `k_lr3` and `k_amult4`; <= 0.5 on
  `ki_lr3` and `ki_amult4`.
- **Q6 (= K5).** RegMean(1e-6) worst excess of `k_lr3` and `k_amult4` >= 2 x
  that of `ki_lr3` and `ki_amult4` respectively.

Branches:

- All hold: the paper says the ablation and the two training changes were
  repeated on Qwen2.5-7B with the same outcome, and gives the numbers.
- Q1 or Q3 fails for `s_sait` or `s_iast`: on Qwen the regime is not set by the
  initialisation seed alone; the paper says so and the claim in Section 3.3 is
  limited to Llama.
- Q4 fails: task arithmetic is not indifferent to the seeds on Qwen; reported
  as such.
- Q5 or Q6 fails for a change: that change leaves (or weakens) the collapsed
  regime on Qwen, and the paper reports it as a base-dependent exception.

---------------------------------------------------------------------------
## Rules

- This file is committed before `gen_garg.py`; `gen_garg.py` is committed before
  any training job is submitted.
- The analyzer reports a part only when all of its cells exist. No threshold
  moves after this commit.
- A smoke test (a few training steps, a tiny evaluation) may run before the
  cells; its outputs go to a separate directory and are not read by the
  analyzer.
- A deviation forced by the code or the cluster is written below with its date,
  before the cells it affects.

## Deviations

(none yet)
