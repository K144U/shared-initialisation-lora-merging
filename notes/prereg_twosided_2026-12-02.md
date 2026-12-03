# Registration: factor-wise merges, dense WUDI and the GSM8K re-scoring

Written 2026-12-02, before the generator, the runner and any cell. No cell of
this experiment has been run on any machine.

## Why

1. Every merge in the paper so far combines the products `s B_t A_t`. Merges
   that combine the `A` factors and the `B` factors separately are also in wide
   use: five `combination_type` options of PEFT's `add_weighted_adapter`
   (`linear`, `ties`, `dare_linear`, `dare_ties`, `magnitude_prune`) and
   LoraHub's rule. Their behaviour should depend on the shared initialisation in
   the **opposite** direction to the linear solvers.
2. Published WUDI ends at full rank. We only ever ran it truncated to rank 16,
   and we never ran the plain sum of the updates, which is where WUDI starts.
3. The GSM8K scorer stopped generation at 256 new tokens. On some models that
   cuts a large share of the answers (60% for base Qwen2.5-7B), so the accuracy
   comparisons are partly comparisons of answer length.

What was already known when this was written: all published NLL and accuracy
cells, including those of points 2 and 3; the PEFT and LoraHub source code; the
report of 2505.15875 that factor-wise merging costs accuracy; and that 2610.12728
states factor-wise merges are exact when a factor is shared.

## Algebra

With `T` adapters, uniform PEFT weight `w` and common scaling `s`, PEFT `linear`
returns `w s (sum_i B_i)(sum_j A_j)`. LoraHub with coefficient `c` on every key
returns `c^2 s (sum_i B_i)(sum_j A_j)`, so the two are one rule with
`w = c^2`. LoraHub gets no separate cells; a unit test pins the identity.

- Shared `A`: the product is `w T s sum_i B_i A`, the sum merge times `w T`.
  `w = 1/T^2` gives the mean merge and `w = 1/T` gives the sum.
- Independent `A_i`: the product also holds the `T(T-1)` cross terms
  `B_i A_j`, `i != j`, in which one task's `B` acts on another task's
  projection of the input. They do not vanish for any `w`.

## Design

- Bases: Llama-3.1-8B, Mistral-7B, Qwen2.5-7B, Yi-1.5-9B. Cohorts: `seed1-3`
  (shared `A_0`) and `indep1-3` (one draw per adapter), four tasks each. 24
  (base, cohort) units. The adapters are the existing ones; nothing is trained.
- **Scale.** Each rule is merged once at its mean-equivalent setting and the
  product is then multiplied by `c` in {1, 2, 4}; `c = 4 = T` is
  sum-equivalent. Mean-equivalent means: product rules, weights `1/T`; PEFT
  `linear`, `dare_linear`, `magnitude_prune`, `w = 1/T^2`; PEFT `ties`,
  `dare_ties` (which already average the surviving entries), `w = 1`.
- **Selecting c.** For each (rule, base, cohort), `c` minimises the worst-task
  excess NLL on the **selection half** (evaluation examples 500 to 999 of each
  task). Everything reported comes from the **test half** (examples 0 to 499),
  and GSM8K accuracy uses the same first 500 problems, so no reported number is
  computed on an example that chose a scale. Ties go to the smaller `c`.
- **Overlap.** Evaluation examples whose prompt also occurs in the training
  slice are flagged by the runner and left out of every NLL in this experiment.
- **Excess NLL** is the merged model's token-mean NLL on a task minus that of
  the task's own adapter. *Worst excess* is its maximum over the four tasks.
- **Rules.**
  - product: mean, TIES (0.2), DARE (0.2), DARE+TIES (0.2), magnitude pruning
    (0.5) with the scale grid; KnOTS+TIES and TVQ 2-bit at `c = 1`.
  - factor-wise, by calling the installed PEFT function itself: `linear`,
    `ties` (0.2), `dare_linear` (0.2), `dare_ties` (0.2), `magnitude_prune`
    (0.5), with the scale grid.
  - solvers at rank 16: adapter-only RegMean at 1e-6 and 0.01, WUDI published
    (Adam, 300 steps), WUDI closed form.
  - dense, no truncation (the update is added to the layer output directly):
    mean, sum, WUDI published, WUDI closed form.
- **Accuracy.** GSM8K exact match on 500 test problems and HumanEval pass@1 on
  all 164, greedy, with **1024** new tokens for both, for every rule at its
  selected `c` (and the product mean also at `c = 1`), the base model and the
  task's own adapter. The runner stores the number of generated tokens and
  whether the model ended the answer itself.
- All cells use the plain transformers + PEFT loader and batched evaluation, so
  no number here is compared with a number from an older harness, except in the
  gate below.

## Gate before any unit

Base-model and own-adapter NLLs (1000 examples, no overlap filter) must match
the published `nll_tau` of `eval_matrix_seeds` / `eval_a1_indep` within 0.01
nats on every (base, task) for `seed1`. The published values come from the
Unsloth loader and one example at a time, hence 0.01 and not 0.002. If a base
fails, its units do not run until the cause is found.

## Predictions

Units are paired by index: `seed k` with `indep k`. "Base mean" is the mean over
the three cohorts of an arm.

- **F1 (identity).** On shared cohorts PEFT `linear` at `c = 1` equals the dense
  mean: |difference in worst excess| <= 0.02 nats in at least 11 of 12 cohorts.
- **F2 (the reverse effect).** For PEFT `linear` at the selected `c`, the base
  mean of the worst excess is higher on independent than on shared cohorts by at
  least 0.05 nats on at least 3 of 4 bases, **and** on those bases the same
  difference for the product mean is less than half as large.
- **F3 (not one rule).** At least 4 of the 5 PEFT factor-wise rules have a higher
  base-mean worst excess on independent than on shared cohorts on at least 3 of
  4 bases.
- **F4 (accuracy).** On independent cohorts, PEFT `linear` scores at least 5
  GSM8K points below the product mean (both at the selected `c`), base mean, on
  at least 3 of 4 bases; on shared cohorts the two are within 3 points on at
  least 3 of 4 bases.
- **W1 (dense WUDI).** Dense published WUDI still scores at least 10 GSM8K points
  lower on shared than on independent cohorts, base mean, on at least 3 of 4
  bases.
- **W2 (sum).** The dense plain sum shows no such gap: its shared and independent
  base means differ by less than 10 points on at least 3 of 4 bases.
- **S1 (cap).** With 1024 tokens, at most 5% of answers are cut in every GSM8K
  run whose accuracy is above 0.10.
- **S2 (averaging).** On independent cohorts, published WUDI at rank 16 does not
  beat the product mean by more than 3 GSM8K points on any base, base mean. If
  it does, the solvers have an advantage we must report.

## Branches

- **F1, F2 and F3 hold:** the paper states a two-sided result. One hidden
  choice, whether the adapters shared their initial `A`, decides which family of
  merges is safe: solvers need independent draws, factor-wise merges need a
  shared one, and product averaging is indifferent.
- **F1 holds, F2 or F3 fails:** the paper reports that factor-wise merges
  tolerate independent draws at their best scale, and stays one-sided.
- **F1 fails:** our description of the shared arm is wrong somewhere. No claim
  about factor-wise merges until it is explained.
- **W1 fails:** the published failure of WUDI on shared cohorts comes from our
  rank-16 truncation. The paper's WUDI claims are withdrawn and replaced by the
  dense numbers.
- **W1 holds, W2 fails:** the sum itself fails on shared cohorts, so WUDI's
  failure cannot be given to its solve. The text must say so.
- **S1 fails for a run:** it is listed with its cut rate. The cap is not raised
  again.
- **S2 fails:** averaging is not the best baseline on that base, and the text
  says where.

## Rules

The analyzer refuses to report until all 24 units are complete. No threshold
above moves after this commit. A deviation forced by the code or the cluster is
written below with its date, before the cells it affects.

## Deviations

- **2026-12-02, before any cell: which training slices the overlap mask uses.**
  The text above says "the training slice". There are several: shared cohort `k`
  shuffled its data with seed `k`, and all independent cohorts with the
  evaluation seed. Only the shared cohorts therefore ever trained on evaluation
  rows of Alpaca and Magicoder. The mask is the union over all four training
  seeds (1, 2, 3, 20260518), so every cohort of both arms is scored on the same
  rows, none of which any adapter saw. This removes an advantage the shared
  cohorts had; it makes no prediction easier except through that.
- **2026-12-03, after the gate ran and before any unit: the gate failed, and why.**
  Mistral (largest difference 0.0012) and Qwen (0.0006) passed. Llama missed by
  0.0006 on one entry (base model on Magicoder, 0.0106 against the limit 0.01)
  and Yi failed (0.0298). No unit had run. Causes:
  - *Llama: the reference, not the model.* The reference values came from
    Unsloth-loader cells and the runner uses the plain loader. Our older
    plain-loader cells (34 for this cohort, all with identical values) give the
    same number as the new run: base on Magicoder 0.4640 old, 0.4641 new. The
    reference for Llama, Mistral and Qwen is now the published plain-loader cell
    `eval_precision_f64/<base>__rd_l0_rerun_s1__seed1.json`. The tolerance stays
    0.01.
  - *Yi: a real difference in tokenisation.* The base model's tokenizer puts an
    extra piece before the newline that follows `<|im_end|>`; the tokenizer saved
    with the adapters, the one they were trained with, does not (one token per
    example, on all 1000). The runner now uses the adapters' tokenizer for every
    base. For the other three the two tokenizers agree on all 240 examples
    checked. The Yi reference stays the Unsloth-loader cell, whose token counts
    are those of the adapters' tokenizer, and Yi runs its gate again. With the
    base tokenizer the failed run matched our older plain-loader Yi cells within
    0.0012, so those older cells carry the extra token.
  - The gate is now kept per base: a unit runs only if its own base has passed.
- **2026-12-03, no unit complete: generation engine, scorer crash, restart.** Three
  units had run for 2.5 hours under static batches of 32, each of which waits for
  its longest answer, and had finished 1 to 3 of their 20 rules. They were stopped.
  - Generation now refills finished rows (`eval/continuous.py`, 64 rows).
    `tests/test_continuous.py` checks that every answer equals the one the prompt
    gets when run alone. Limit, prompts, scoring and greedy decoding are unchanged.
  - One unit had crashed: a merged model wrote a number of several hundred digits,
    which Python reads as infinity, and `_normalize_number` could not round it. The
    scorer now keeps such a number as text, which is scored as wrong.
  - Every unit starts again from nothing, so all 24 use one engine, and the gate
    runs again for all four bases with the final code. The partial results are kept
    in `twosided_static_batches_1203` and are used only to compare the two engines
    on the same model and questions. While sizing the fix I saw the answer lengths
    and the selected scales of three finished rule files, and no accuracy or excess
    by arm. Nothing in the predictions or the design was changed.
