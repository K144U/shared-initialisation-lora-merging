# Reviewer audit of the JIIS manuscript, 2026-12-15

What was read for this audit:
- the main paper (`paper/jiis.tex`, all of `paper/jiis/s*.tex`, `abstract.tex`, `declarations.tex`);
- the supplement (`app_*.tex`, including the generated tables);
- the cover letter;
- the code behind the main claims (`code/phase3/eval/run_cohort_cell.py`, `merging/wudi.py`, `training/train_lora.py`, `scripts/measure_subspace_geometry.py`, `paper/jiis/verify_claims.py`, `README.md`, `requirements.txt`);
- the training configs on the cluster (`lora_seeds/`, `lora_indep/`);
- the prereg_garg outputs (`garg_summary.json`, `garg_geometry.json`, run on the cluster 2026-12-15);
- the official WUDI-Merging repository and the arXiv paper 2503.08099v2, read through the web-fetch tool.

Every number below comes from those files, from a computation stated next to it, or from the WUDI sources named. Items marked "verify" come from memory or from a paraphrase and must be checked against a registry before anything is cited.

---

## 0. Verdict in one paragraph

The geometric finding is solid. A shared initial `A` gives near-identical input subspaces (median principal cosine 0.995 to 0.997 against 0.047 to 0.050), on four LLMs. The seed ablation now holds on two bases (Llama and, since Part Q, Qwen). The headline merging result also holds in the corrected evaluation and with a translation adapter that learns (F4, all four bases): published WUDI fails on shared cohorts. Four things are not yet ironclad:
1. The abstract and introduction claim more than the evidence gives, in four places (§1.5 D3, D4, D11, D12).
2. The paper contradicts its own newest results: the translation adapter, the "one base" limitation, and F1 and F3, which failed.
3. A reviewer can attack the WUDI result as a calibration or step-size artefact. Two cheap controls would close that (§3, R2 and R3). The WUDI authors' own LoRA experiments, and their hypothesis about LoRA's random initialisation, go unmentioned.
4. The reproducibility package lags the paper. The named "audit script" does not implement Algorithm 1, the requirements do not pin the PEFT version that wrote the adapters, and the public repository is behind the commit trail the supplement cites.

None of this changes the direction of the results. Most of it is text, and a few items need a registered experiment of a few GPU-hours.

---

## 1. Current-state audit

### 1.1 Core contribution, as the materials support it

1. **A measurable property of LoRA cohorts.** If the `T` adapters were created from one random state, their `A` factors start identical. Training moves `A` by about 13% of its norm, so the row spaces stay nearly coincident.
   - Median principal cosine: 0.995 to 0.997 on shared cohorts, 0.047 to 0.050 on independent ones (Table 2).
   - Every one of 9,216 pooled shared cosines is ≥ 0.75; every independent one is ≤ 0.18.
2. **The cause.** A 2×2 seed ablation isolates the initialisation seed:
   - Llama (Table 1);
   - Qwen, Part Q, Q1 to Q6 all hold: cosine 0.996 for both shared-init cells and 0.051 for independent init; κ ≈ 19,800 to 20,600 against 1.65; RegMean excess 0.153 to 0.197 against 0.026; task-arithmetic spread 0.0017.
3. **A first-order theory.** It explains why κ(H̄) rises by four orders of magnitude. The scalar law was calibrated on four Llama cohorts and predicts κ for 8 of 8 new Llama regimes within a factor of 2, and the amplification for 7 of 8.
4. **Prevalence.**
   - Unsloth and LLaMA-Factory defaults produce shared `A`, both from source reading and from measurement on Llama-3.2-1B.
   - 18 of 45 public cohorts are collapsed under the registered audit. Only 6 of the 18 hold distinct tasks one might merge.
5. **Consequences for merging.**
   - Least-squares merges whose matrix is built from the adapters fail on collapsed cohorts: published WUDI, WUDI's closed form, adapter-only RegMean and the authors' own exact interpolator.
   - Averaging, sparsifying and data-built merges do not.
   - PEFT's factor-wise merges depend on the initialisation in unpredicted ways. `dare_ties` fails on shared cohorts on three bases.
6. **A one-minute audit.** It reads only the `A` factors (Algorithm 1).

### 1.2 Methodology

- **Pre-registration.** Every confirmatory test is registered before its compute, and the analyzers refuse partial reads. The commit trail is in Table S-commits.
- **Two evaluations.**
  - The first evaluation (Oct 2026) had a 256-token cap, scored the full evaluation sets with a one-sided train–test overlap and used two loaders.
  - The second (Dec 2026) has 1024 tokens and one loader. The overlap is masked. The scale c ∈ {1, 2, 4} is chosen on examples 500–999, and results are reported on 0–499.
  - Several "immune" rows of Table 3 come only from the first evaluation.
- **Metrics.**
  - The primary metric is the worst-task NLL excess over each task's own adapter.
  - Accuracy is exact match on 500 GSM8K problems and HumanEval pass@1 on 164 problems.
  - The noise threshold is max(floor, 2·SE).
- **Design.** n = 3 cohorts per kind per base, T = 4 tasks, rank 16 on q, k, v and o, lr 5e-5, 2 epochs, instruct models.

### 1.3 Experiments

| Block | Design | Status | Where |
|---|---|---|---|
| Geometry, 4 LLMs | 3 shared + 3 independent cohorts per base | done | §3.4, Table 2, Fig 2 |
| Seed ablation | 2×2 (init × trainer seed) | Llama done; Qwen done 2026-12-15 (Q1–Q6 hold), not in the paper yet | §3.3, Table 1 |
| Training regimes | 7 changes plus independent counterparts | Llama; lr×3 and A-lr×4 also on Qwen (Q5, Q6 hold) | §3.5, Table S-regimes |
| Routes | libraries, continued training, PiSSA, DoRA, CLIP | done | §3.6 |
| Theory tests | 5 registered predictions plus the scalar law | Llama only | §4, Fig 3 |
| Public prevalence | 45 cohorts, registered frame | done; re-read under the max-pair statistic | §5.3, Fig 4 |
| Public merges | adapter-only RegMean on 6 collapsed + 13 separated | done; no specificity (5/6 vs 11/13) | App. merging |
| Second evaluation | 20 rules × 24 cohorts | done; W1 and W2 hold; F1–F4, S1 and S2 fail | §6, App. second |
| Part F | translation adapter fixed, 4 bases | done 2026-12-15: F2, F4, F5 hold; **F1 fails (Mistral), F3 fails (Yi)**; not in the paper yet | prereg_garg |
| CLIP ViT-B/32 | 3 + 3 cohorts, 8 tasks | done; WUDI fails on both kinds | §6.8, Table S-vision |

### 1.4 Key findings, with their numbers

- **Published WUDI, dense, GSM8K (second evaluation), shared against independent:**
  - Llama 0.029 vs 0.688; Mistral 0.001 vs 0.255; Qwen 0.637 vs 0.793; Yi 0.164 vs 0.731.
  - Worst-task excess ratios: 16.9, 45.3, 5.8 and 3.9.
  - With the learning translation adapter (F4), the GSM8K gaps are 67, 25, 10.4 and 62 points.
- **The plain sum that WUDI starts from** differs between the two kinds by at most 5.2 GSM8K points (W2).
- **Adapter-only RegMean at λ = 1e-6:**
  - NLL ratios 4.9, 68, 9.2 and 1.8.
  - With the learning translation adapter (F3): 5.4, 72.6, 6.4 and **1.34 on Yi**.
- **Averaging family:** within 5 points in 52 of 56 comparisons; NLL ratios 0.90 to 1.47. F5 holds in 20 of 20.
- **Averaging at c = 1 against the best of 20 rules:** at most 2.9 GSM8K and 4.5 HumanEval points behind (`verify_claims.py`). This comparison was added after the registered tests.
- **Prevalence:** 18 of 45 public cohorts, 6 of them distinct-task cohorts.

### 1.5 Disconnects between what the code or data do and what the paper says

| # | What the paper says | What the code or data show | Where | Fix |
|---|---|---|---|---|
| D1 | "The seed sets the random state when the adapter is created, the dropout masks and the subset of training examples." | This is true only for **shared** cohorts. Every **independent** config sets `seeds.data: 20260518` (cluster `lora_indep/*.yaml`; logic in `train_lora.py` 158–172). All three independent cohorts therefore train on **the same** data subset per task, while each shared cohort draws its own (seed 1, 2 or 3). This is also why the overlap is one-sided. | s3 lines 12–14; app_details 24–27 (no mention of 20260518) | Describe both arms exactly. Say the seed ablations (Llama, Qwen) hold the data split fixed, so the arm difference in the main grid is not driven by data. Note that the independent arm's spread across cohorts leaves out data-subset variation. |
| D2 | The conclusion names `measure_subspace_geometry.py` as "the audit script"; the README tells users to run it. | It averages the per-pair medians (`measure_subspace_geometry.py` 65, 84, 134). Algorithm 1 takes the **maximum** over pairs. The script returns no collapsed / separated / indeterminate verdict and only runs on the project's own `artifacts/lora/<base>/<task>/<cohort>` layout. No script takes arbitrary adapter folders. | s8 15–18; README 227–240; declarations 28–33 | Add a small `audit_cohort.py <adapter_dir> ...` that implements Algorithm 1 exactly (max over pairs of the median over layers, thresholds 0.9 and 0.5, returns the verdict and n_c, and lists which pairs collapse). Point the paper and README to it. |
| D3 | Abstract: "The one-minute audit tells a user whether such a solver is safe to use." The cover letter says the same. | A *separated* verdict does not mean safe. Adapter-only RegMean fails on 11 of 13 separated public cohorts (App. merging). On CLIP, adapter-only RegMean at λ = 1e-6 scores 0.369 on independent cohorts against 0.739 for task arithmetic (Table S-vision). | abstract 20–21; cover letter | Say: the audit detects the collapse, and a collapsed verdict predicts failure. A separated verdict does not guarantee success, so check the output. |
| D4 | Abstract and contribution 5: averaging "stays within 3 GSM8K points of the best rule on every base model". | `verify_claims.py` (≈160–170) compares averaging at **c = 1** with the best rule at **its selected c**. The protocol's own selection chose c = 4 for averaging on Llama, giving 0.574 and 0.596 against the best, about 0.79. The supplement tables show only the selected-c row, so a reader cannot reproduce the claim. The registered S2 failed, and this comparison was added afterwards. | abstract 17–19; s1 79–83; s6 271–285; Tables S-gsm8k and S-humaneval | Add an "averaging, c = 1" row to both tables. In the abstract, either drop the sentence or say it is a post-hoc comparison at the default weight. The paper's own rule is that post-hoc analyses are marked where they appear. |
| D5 | "The translation adapter did not learn its task." | In the second evaluation the original adapter lowers translation NLL on Qwen (−28%) and Yi (−14%). It is worse than the base only on Llama and Mistral. Part F: the fixed adapters lower it by 8.0 and 8.5% (Llama), 36 and 36% (Qwen) and 14 and 19% (Yi), but only 1.6 and 2.6% on Mistral, so F1 fails there. | s3 16–21; s7 60–61; app_merging 166–168 | Rewrite with these numbers. Report F1 as failed on Mistral. |
| D6 | "Cohorts retrained with the fix on two bases reproduce the results below." | This is superseded by Part F on four bases, and **F3 fails on Yi** (RegMean ratio 1.34 < 2). Yi was already at 1.8 in the second evaluation (0.220 / 0.121). | s3 20–21 | State F2, F4 and F5 hold and F1 and F3 fail, and narrow the adapter-only RegMean NLL claim to Llama, Mistral and Qwen. On Yi the GSM8K gap stays large (0.400 vs 0.722 on the fixed cohorts). |
| D7 | "The seed ablation, the task-count and rank sweep and the out-of-sample test of the scalar law use one base." Contribution 1 has a one-base framing. | Part Q replicates the ablation and two training changes on Qwen (Q1–Q6). | s7 75–77; s1 63–67; s3 Table 1 | Add Qwen rows or a sentence with the Q numbers. Keep "one base" only for the rank and T sweep and the scalar-law test. |
| D8 | "In PEFT version 0.19.1, which wrote all our adapters." The factor-wise results depend on PEFT internals (`merge_utils`). | `requirements.txt` asks for `peft>=0.20`, `transformers>=5.5`, `unsloth>=2026.5` and `torch>=2.6`. A fresh install will not reproduce the factor-wise numbers, and may not reproduce Unsloth's patched defaults. | requirements.txt; app_details 22–24 | Pin exact versions (peft 0.19.1, transformers 5.5.0, unsloth 2026.5.2, torch 2.10) and add a lock file (`pip freeze` / `conda env export`) from the cluster env. |
| D9 | "AdamW with weight decay 0.01 … read from the configuration files, the saved training arguments or the code." | No config sets it, and no training arguments were saved next to the adapters. The value comes from Unsloth's patched `SFTConfig` defaults (`unsloth/models/rl.py`: `"weight_decay": 0.01`). It is correct but undocumented. | app_details 1–3, 20–21 | Say it is Unsloth's default at the pinned version. |
| D10 | "In the first evaluation only the shared cohorts had seen about 13% … That advantage works against our findings." | The excess is merged NLL minus *own-adapter* NLL. Memorised prompts lower the own adapter's NLL more than the merged model's, so the overlap **inflates** the shared cohorts' excess for every merge. That biases toward "shared is worse", which favours the failure findings and works against the null ones. | s7 84–86 | Correct the direction. Say the second evaluation removes the overlap and the failures remain. |
| D11 | "The collapse breaks **exactly** the merges that solve a least-squares problem built from the adapters alone." | PEFT `dare_ties` (not a solver) fails on shared cohorts on three bases. TSV-M was predicted exposed and was not. The rule was restated after both. | s1 75–78; s6 323–330 | Drop "exactly". Name what failed: the three adapter-built least-squares merges tested, and PEFT `dare_ties`. |
| D12 | Abstract: "finds this collapse in at least 18 of 45 public LoRA cohorts." | Only 6 of the 18 are distinct-task cohorts; 12 are versions or checkpoints of one model. The main text says so (s5 112–124), the abstract does not. | abstract 12–13; s1 72–74 | Add the 6 to the abstract, or rephrase as "including LoraHub's 196 FLAN adapters and the KnOTS language cohort used as a benchmark". |
| D13 | Table 1 reports κ as the median over layers; Table 2 reports the mean. | Both are labelled in the text, but readers compare 1.11e4 with 1.76e4. | s3 74, 113–115 | Use one statistic in both tables (the median). |
| D14 | "Fisher's exact test, p = 0.78." | That is the one-sided p (collapsed fail more often). Two-sided p = 1.0 for [[5,1],[11,2]]. | s6 319; app_merging 213 | Say "one-sided". |
| D15 | Table S-commits is "the commit trail" in the public repository. | The public repo is at `e00eefd`. Local is at `f4ff503` with uncommitted s6 and s7 edits. prereg_garg (rules `de6aae8`, generator `ebba5c6`, keeper `ae4ecd1` and `f4ff503`) has no row, and its results are not synced or committed. | app_prereg 50–94 | Sync, commit, add the rows, re-publish (user approval), then remap hashes and run the ancestry checks. |
| D16 | "Merges are truncated back to rank r … scaled by c ∈ {1, 2, 4}." | Only the product and factor-wise rules are scale-selected. KnOTS, TVQ, both RegMean ridges and all WUDI variants run at c = 1 only (`run_cohort_cell.py` 42–55). | s6 38–42 | Say this in the main text; at present it is only in the supplement. It matters for R3 below. |
| D17 | TIES on Llama is 23 and 19 points lower on shared cohorts. "They come from the choice of scale, not from the cohorts." | Accuracy was computed only at the selected c (`run_cohort_cell.py` 178): c = 2 shared, c = 1 independent. No common-scale accuracy exists, so the claim rests on the averaging analogy. | s6 176–181 | Measure it (M8 below) or soften to "probably". |
| D18 | WUDI is "the one published data-free method we found whose least-squares matrix is built from the task updates", run "as its authors run it". | Correct as far as it goes. The WUDI paper (arXiv 2503.08099v2, §4.2 "Results of Merging LoRA Fine-tuned Models") merges **LoRA** adapters itself. On Flan-T5-base GLUE it reports 81.2 vs TIES 77.5 and AdaMerging++ 78.3 (individual 84.6). On Qwen-14B it reports 55.69 vs task arithmetic 54.70 (individual 58.67). The authors attribute smaller LoRA gains to "random initialization of LoRA". The paper does not mention this. | s2 32–34; s6 19–24 | Cite it and say how our finding refines their hypothesis: what matters is whether the draw is *shared*. Our result predicts their LoRA cohorts were separated (see M5). Verify the exact sentence in the arXiv HTML before quoting. |

---

## 2. Gap analysis

### 2.1 Missing baselines

1. **Downscaled exposed merges.**
   - The paper reports that published WUDI's merged update is 8.6 to 12.5 times the mean update on shared cohorts, and the exact interpolator 43 to 64 times. Yet no exposed merge is ever evaluated below c = 1.
   - The scale grid {1, 2, 4} only scales up, and the solvers are not scale-selected at all (D16).
   - "Rescale the merge" is the first fix a reviewer will try. See R3.
2. **Data-built solvers under the second evaluation.** RegMean with activation Grams (α = 0.9), MaTS, diagonal Fisher and TSV-M appear only in the first evaluation. That evaluation had the 256-token cap and the one-sided overlap. The "data-built merges are unaffected" sentence in the abstract therefore rests on the flawed evaluation.
3. **LoRA-specific modern merges.**
   - Core Space merging (Panariello et al., 2025) is already cited because it uses the collapsed KnOTS Llama-3-8B cohort as its benchmark, but it is not run.
   - LoRA-LEGO (rank-wise clustering of LoRA units, verify) is a data-free subspace merge whose clustering should behave differently on shared `A`.
   - Iso-C / Iso-CTS (Marczak et al., ICML 2025, verify) is in the bib but not tested.
4. **A WUDI step-size baseline.** The official ViT code uses Adam lr 1e-5 and the RoBERTa path 2e-5, both for 300 iterations from the sum, with scaling 1. These were verified in the repo. Adam's step is scale-free, so lr has units of parameter size.
   - LoRA update entries here are small: RMS 7.1e-5 (shared) and 7.2e-5 (independent) per coordinate on Llama, 24 sampled layer updates, computed for this audit.
   - Three hundred steps at 1e-5 allow up to 3e-3 per coordinate.
   - No sweep shows how the failure depends on lr × steps. The 3000-step run is the only point.

### 2.2 Missing ablations and controls

1. **Stronger adapters.** All four bases are instruct models.
   - The GSM8K adapter trails its base on three of four bases, and the Magicoder adapter trails on two.
   - The original translation adapter failed on two bases; the fixed one still fails F1 on Mistral.
   - The accuracy results therefore measure how much base-model ability a merge preserves more than how much adapter skill it combines.
   - There is no replication with adapters that carry clear skill: a pretrained (non-instruct) base, lr around 2e-4, all linear modules.
2. **Geometry on all modules.**
   - The eight sampled modules are every eighth entry of an alphabetical list. On Llama, Mistral and Yi all eight are `k_proj` (app_details 31–36).
   - A reviewer can say the audit's evidence comes from one projection type.
   - Recomputing on all LoRA modules is CPU-only.
3. **T = 2 merges.** These are the most common merges in practice. Geometry at T = 2 is measured (κ 3.9e3), but no merge outcome at T = 2 is.
4. **TIES on Llama at a common scale** (D17).
5. **WUDI diagnostics on CLIP.** The "8 times the mean" reading for CLIP is untested, and the diagnostics (amplification, share outside the row spaces) cost one merge per cohort. This is Garg's point 4, still open.
6. **Data-dependent initialisations.** EVA, CorDA and LoRA-GA (verify; PEFT exposes `init_lora_weights="eva"` and `"corda"`) build `A` from each task's data. Top activation or gradient directions are shared across tasks, so cohorts may be *partially* collapsed. The paper's route list (PiSSA, OLoRA, MiLoRA, HydraLoRA, FFA and FedSA) leaves this class out. A geometry-only check is cheap.

### 2.3 Edge cases not covered

- Mixed ranks or mixed target modules within a cohort are covered only on public cohorts and by the "rank" and "module" perturbations. That is adequate.
- MLP modules (gate, up, down) are never trained in our cohorts.
- Quantised bases (QLoRA) use the same PEFT init path, so collapse is expected but not measured.
- Larger models (> 9B): geometry does not depend on size, but this is not shown.
- Diffusion-model LoRA merging, the largest real-world use of LoRA merging, is not mentioned as out of scope.
- VeRA (verify) shares frozen random matrices by design, so it is collapsed by construction. It belongs in §2.1 next to HydraLoRA, FFA-LoRA and FedSA-LoRA.

### 2.4 Statistical rigour

- **n = 3 cohorts per kind.** The threshold of 2·SE is lenient for detecting effects; the t multiplier for about 4 degrees of freedom is about 2.8. For the *null* claims ("unaffected", "within 5 points") it is not an equivalence test. The large effects (ratios 5 to 70) survive any reasonable test. The nulls and the borderline cases (Q6 lr×3 at 2.2×, F4 Qwen at 10.4 points, Yi RegMean) need confidence intervals.
- **The independent arm's spread is understated.** The three independent cohorts share their data subset (D1), so the SE used in the thresholds leaves out data variation in that arm.
- **"Within 5 points in 52 of 56"** is descriptive, with no CIs. Four exceptions in 56 are consistent with chance at this n, but that should be shown, not asserted.
- **Multiple comparisons** (20 rules × 4 bases × 2 benchmarks) are not discussed. A single sentence plus CIs would do.
- **Post-hoc analyses in headline positions** (D4). The averaging-versus-best claim is in the abstract while its registered counterpart (S2) failed. A reviewer sensitive to forking paths will see this as harking.
- **Scale selection by NLL is misaligned with accuracy** (Llama averaging picks c = 4 and loses 20 points). The paper says so, but every selected-c accuracy in the tables inherits it.

### 2.5 Unstated or under-stated assumptions

- **Equal task weights and no coefficient tuning.** Practitioners tune λ for task arithmetic (0.3 to 0.5). The c grid covers part of this.
- **The ridge recommendation λ = 0.01 is not scale-invariant.** Kaiming-uniform `A` has nonzero Gram eigenvalues of about 1/3, so 0.01 is about 3% of them. With a rescaled `A` (rsLoRA scaling choices, `A_0 × 0.25`, longer training) the same λ means something else. State it relative to the Gram, for example λ = c · mean nonzero eigenvalue.
- **The projector model of curvature** behind κ(H̄) is acknowledged. The matrices the solvers actually invert (Σ AᵀA + λI; Σ DᵀD/‖D‖²) have their own condition numbers, which appear only in Fig S-ridge.
- **The worst-task excess** is the only registered NLL summary. A mean-task excess as a robustness check is available from the existing files.

### 2.6 Data leakage: what is clean and what is not

- **Clean in the second evaluation:**
  - the overlap mask (339 Alpaca and 298 Magicoder prompts dropped);
  - scale selection on 500–999, reporting on 0–499;
  - GSM8K accuracy on test problems 0–499, which the selection does not use;
  - HumanEval, used only for accuracy.
- **Still leaky:**
  - The first-evaluation rows (λ* chosen on the scored sets; overlap). The paper acknowledges this, but Table 3 mixes those rows with clean ones.
  - The "best of 20 rules" is chosen on the reporting half. That flatters "best" and is conservative for averaging, so it is acceptable, but say so.
  - Part F's WMT19 training stream against validation pairs is disjoint. Fine.

### 2.7 Reproducibility gaps

1. There is no runnable audit for arbitrary adapters (D2).
2. Versions are unpinned (D8).
3. The public repo is behind the commit trail (D15). The Part F and Q results live only on the cluster.
4. The trained adapters are "available on request". About 96 main-grid adapters (rank 16, attention only) are roughly 2.5 to 5 GB. The audit's value is that others can run it, and released cohorts let them check the paper's numbers. This was decided as "no Zenodo deposit" on 2026-11-12; the Hugging Face Hub is an alternative. User decision.
5. The data seed 20260518 is undocumented (D1), and so is the weight-decay source (D9).
6. The October per-run outputs exist only under `STUDENT-ACCOUNT` on the cluster, per memory. This is fine for "on request", but note it.

### 2.8 Missing related work (verify every entry before citing)

| Topic | Why a reviewer expects it | Candidates |
|---|---|---|
| WUDI's own LoRA experiments | directly concerns the lead result (D18) | Cheng et al. 2025, §4.2, Tables 4 and 6 (verified by fetch; quote exactly) |
| Datasets and models | journal requirement; attribution and licences | GSM8K (Cobbe et al. 2021), Alpaca, alpaca-cleaned, Magicoder-OSS-Instruct, WMT19, HumanEval (Chen et al. 2021), IFEval, Dolly, XSum, CodeAlpaca, the 8 CLIP datasets, Llama-3.1, Llama-3.2, Mistral-7B, Qwen2.5, Yi-1.5, CLIP |
| Training variants named but not cited | §3.5 and §3.6 name them | DoRA, rsLoRA, LoRA+, Adam/AdamW, Kaiming init, principal angles (Björck & Golub 1973), chrF |
| Factor-wise aggregation is inexact | §6.6's cross-term argument is known from federated LoRA | FedEx-LoRA (exact aggregation), FLoRA (stacking) |
| Shared random matrices by design | completes §2.1 | VeRA |
| Data-driven inits | new route to (partial) collapse | EVA, CorDA, LoRA-GA |
| LoRA-specific merges | "subspace methods" coverage | Core Space (already cited, not run), LoRA-LEGO, Iso-C |
| Tooling | how people actually merge | MergeKit (Goddard et al. 2024) |
| JIIS fit | scope | the JIIS LoRA/PEFT evaluation paper noted in memory (10.1007/s10844-026-01097-w, verify) |

The bibliography has 62 entries, but the main text cites only 39 keys and cites no dataset or base model at all (checked with grep over `jiis/s*.tex`).

### 2.9 Limitations not acknowledged, or acknowledged too quietly

- On CLIP, adapter-built solvers also fail on *independent* cohorts (0.369 against 0.739), and published WUDI fails on both kinds. The clean "separated → solver fine" picture holds only for the four LLMs at T = 4.
- Adapter-only RegMean and the exact interpolator are the authors' constructions. WUDI is the only published member of the exposed class that was found.
- WUDI's authors report it working on LoRA cohorts (D18).
- The independent arm shares one data subset (D1).
- Every result uses attention-only rank-16 adapters at lr 5e-5 for 2 epochs. The lr ×3 and 4-epoch regimes are geometry and RegMean NLL only.

---

## 3. Stress test: the toughest objections and how to answer each

**R1. "Limited novelty: a shared seed gives a shared A, which is obvious, and near-duplicate subspaces make a solve ill-conditioned, which is textbook."** Neurocomputing desk-rejected an earlier version on this ground.
- *Fix (framing):*
  - Lead with what is *not* obvious. The collapse survives training (A moves 13%). It is the default in two major fine-tuning stacks. It is present in public benchmark cohorts (KnOTS' language cohort, used again by Core Space). It silently breaks a published ICML method run as published.
  - Cite WUDI's "random initialization" hypothesis and show that ours is the sharper, tested version.
  - Present the paper as an evaluation and diagnosis study, as the cover letter already does.
- *Fix (evidence):* M4 (more merges) and M5 (audit the cohorts other merging papers used).

**R2. "Your WUDI failure is an implementation or step-size artefact: WUDI fails on CLIP on both kinds of cohort, which suggests your port is wrong."**
- *Evidence for the reviewer:*
  - CLIP published WUDI scores 0.454 and 0.358 against 0.74 for averaging.
  - Adam's per-coordinate budget (3e-3) is about 40 times the RMS LoRA entry (7e-5).
- *Evidence against:*
  - The loss, initialisation (sum), optimiser (Adam lr 1e-5, wd 0), 300 iterations and scaling 1 match the official `vit/wudi_main.py` line for line (verified for this audit).
  - The WUDI paper uses the same lr on its own LoRA experiments.
  - The closed form fails too, and 3000 steps make it worse, so the objective itself is bad on collapsed cohorts.
- *Fix:*
  - (a) State the line-by-line equivalence with the official code in the supplement, and say `tests/test_wudi.py` checks the factored loss against the official dense form.
  - (b) Reproduce WUDI's published ViT-B/32 8-task result (85.2) with the public full-fine-tuning task vectors, on the same code path.
  - (c) A registered lr × steps sweep (M3) showing the shared–independent gap grows with the distance Adam travels and vanishes as lr → 0, where WUDI becomes the plain sum (W2).
  - (d) Record the WUDI diagnostics on CLIP.

**R3. "It is only a scale problem. The merged update is 10 times too big; multiply by 1/10 and it works."**
- *Why it bites:* the paper itself reports amplifications of 8.6 to 12.5 times (published WUDI) and 43 to 64 times (exact interpolator) and never evaluates below c = 1 (D16).
- *Fix (experiment, register first):* evaluate published WUDI, WUDI closed form and adapter-only RegMean at λ = 1e-6 at c ∈ {1/16, 1/8, 1/4, 1/2, 1}, select c on examples 500–999 as for the other rules, and report GSM8K at the selected c.
  - If downscaling rescues the shared cohorts, the paper must say so and §7.1's "no repair for WUDI" changes.
  - If it does not (the diagnostics suggest a quarter of the energy lies off the row spaces, a direction error), the objection is closed.
  - Either way, the answer must be known before submission.

**R4. "Your adapters are weak and your bases are instruct models; merging results on such adapters say little about merging adapters that carry skill."**
- *Fix:*
  - Integrate Part F (translation now learns on three bases).
  - Report normalized accuracy (merged / own adapter) alongside raw accuracy.
  - Ideally, M2: a compact replication on a pretrained base with lr around 2e-4 on all linear modules, one or two cohorts per kind, and a small rule set (mean, TIES, published WUDI, adapter RegMean, PEFT `linear` and `dare_ties`).
- *Framing:* WUDI on shared cohorts destroys even the base model's ability (GSM8K 0.03 against a base of 0.78), so the failure does not depend on adapter quality. "Averaging is a strong default" does depend on it; scope that claim.

**R5. "Adapter-only RegMean and the exact interpolator are straw men you built, and on public cohorts adapter-only RegMean fails whether or not they are collapsed. Your audit does not predict anything there."**
- *Fix:*
  - Present the two constructions as mechanism probes, not as methods anyone uses.
  - Fix D3.
  - Report the CLIP independent failure plainly.
  - Lean on WUDI (published) and PEFT `dare_ties` (widely used) as the practical cases.

**R6. "18 of 45 is inflated: two thirds are versions of one model."**
- *Fix:* fix D12. Emphasise the six distinct-task cohorts, among them LoraHub's adapters and the KnOTS cohort that later merging papers benchmark on. That is the actual risk to the literature.

**R7. "n = 3 per arm, no confidence intervals, and the null claims have no equivalence test. And the two arms differ in their training data too."**
- *Fix:*
  - Fix D1.
  - Add a cluster bootstrap over cohorts and problems giving 95% CIs for every shared−independent difference in Fig 6 and Table 3. Use the registered first-evaluation equivalence margins (3 GSM8K, 5 HumanEval points) as the equivalence frame for the nulls.
  - Point out that the seed ablations hold the data fixed on two bases.

**R8. "Your geometry comes from eight `k_proj` modules."**
- *Fix:* M6, all modules, CPU only. Report the distribution of per-module cosines per base.

**R9. "Table 3 mixes two evaluations, one of which you yourself call flawed."**
- *Fix:* M1 (re-run the dagger rows under the second evaluation) or split Table 3 by evaluation and soften "data-built merges are unaffected" in the abstract to "were unaffected in the first evaluation".

**R10. "You promote post-hoc comparisons to headlines after the registered one failed."**
- *Fix:* fix D4 and keep every post-hoc result out of the abstract or labelled there. This is cheap and removes the easiest rejection line against a paper whose currency is pre-registration.

**R11. "The theory is a standard second-order expansion, tested on one base, and its agreement check is not a prediction."**
- *Fix:*
  - Shorten §4 (also helps the page budget, §4.3 below) and keep the scalar-law out-of-sample test as the claim.
  - Part Q gives a free, **unregistered** transfer check with Llama's constants on Qwen (computed for this audit from `garg_geometry.json`): the amplification law fits (exact/law 1.02 to 1.03 on three cohorts, 0.82 on lr×3). The κ law misses by a factor of 2.02 to 2.10 on three cohorts (0.87 on lr×3).
  - Report this only as a post-hoc observation, if at all. Qwen's sampled modules mix q and k projections. It supports "amplification, not κ, is what a solver responds to" (§7.2).

**R12. "The factor-wise section is a list of unexplained failures, and the cross-term issue is known from federated LoRA."**
- *Fix:*
  - Cite the federated exact-aggregation work.
  - Add the Mistral reading from existing data: on Mistral even the dense sum (4 times the mean) scores 0.167 and 0.219 on GSM8K against 0.497 and 0.488 for the dense mean. Mistral loses about 30 points to a 4× update, the most of any base (Llama −21, Yi −12, Qwen −7). A merged update 25 to 31 times the mean then breaks it on both kinds of cohort.
  - This turns one "unexplained" item into a reading backed by numbers already in Table S-gsm8k; label it post hoc.

**R13. "WUDI's own authors evaluated it on LoRA adapters and it worked."**
- *Fix:* fix D18 and run M5. If their Flan-T5-base and Qwen-14B LoRA cohorts are public and the audit finds them separated, that is a striking confirmation. If collapsed, we must explain why WUDI worked there.

**R14. "Reproducibility: the audit tool does not exist as described, versions are unpinned, the adapters are not released."**
- *Fix:* D2, D8 and D15 now; release the adapters (user decision).

**R15. "Out of scope for an information-systems journal."**
- *Fix:* the cover letter should present the public-hub audit as model-repository provenance and metadata quality, which is an information-systems problem. Cite one or two JIIS papers on model reuse or PEFT after verifying them.

**R16. "The ridge advice (λ = 0.01) is arbitrary and not scale-invariant."**
- *Fix:* state it relative to the Gram scale (§2.5) and keep "sweep on held-out data".

---

## 4. Prioritised action plan

Project rules apply throughout:
- register each new experiment before its generator;
- never edit an old registration except through dated deviations;
- analyzers refuse partial reads;
- read every number from the result files.

### 4.1 Critical: fix before submission

| ID | Action | Where | Cost |
|---|---|---|---|
| C1 | Integrate Part F and Part Q.<br>• Rewrite the translation sentences (D5, D6).<br>• Add Qwen to the seed ablation and two training regimes (D7).<br>• Report **F1 failed (Mistral)** and **F3 failed (Yi)** in the text and in Table S-failed.<br>• Narrow the adapter-only RegMean NLL claim on Yi.<br>• Add a short Part F/Q section and generated tables to the supplement. | s1, s3.1, s3.3, s3.5, s6.4, s7.3; app_prereg; new supplement subsection | text + table generator; no GPU |
| C2 | Remove the abstract and introduction overclaims: D3 (audit "safe"), D4 (post-hoc averaging headline), D11 ("exactly"), D12 (18 of 45 without the 6). Mirror the changes in the cover letter. | abstract, s1, s6.8, s7.1, cover_letter.md | text |
| C3 | Describe the seeds exactly (D1): data seed 20260518 for the independent arm, per-cohort data seeds for the shared arm. Correct the overlap direction (D10). Make D16 explicit (which rules are scale-selected). | s3.1, s6.2, s7.3, app_details | text |
| C4 | Cite and discuss WUDI's own LoRA experiments and its "random initialization of LoRA" hypothesis (D18). Verify the quote in the arXiv HTML first. | s2.2 or s6.1, s6.3 | text, 2 to 4 sentences |
| C5 | Cite every dataset, base model and named method (§2.8, rows 2 and 3). Check each against a registry and add it to `reference-audit.md`. | s3, s5, s6 | about 15 references, ~0.4 page |
| C6 | Register and run the downscaling control (R3): published WUDI, WUDI closed form and adapter-only RegMean at λ = 1e-6, c ∈ {1/16 … 1}, selected on 500–999. At least one shared and one independent cohort per base (8 cohorts); all 24 if affordable. | new registration; s6.3, s7.1 | estimate 0.5 to 1.5 GPU-h per cohort (3 merges, 5 NLL passes, 3 accuracy runs) |
| C7 | Document WUDI fidelity: in the supplement, a line-by-line correspondence with the official code (loss, sum initialisation, Adam 1e-5, 300 iterations, scaling 1) and the existing `tests/test_wudi.py` equivalence. | app_merging (WUDI subsection) | text |
| C8 | Ship the audit: `audit_cohort.py` implementing Algorithm 1 exactly (D2). Point s8, the declarations and the README to it. Test it on seed1, indep1 and one public cohort, and check it reproduces the max-pair re-read. | code/phase3/scripts, README, s8 | ~1 h |
| C9 | Release hygiene:<br>• sync and commit the Part F/Q results;<br>• pin exact versions and add a lock file (D8);<br>• say where the weight decay comes from (D9);<br>• add the prereg_garg rows to Table S-commits (D15);<br>• re-publish the public repo (needs your approval);<br>• rerun the ancestry checks, `verify_claims.py` (extend it to Part F/Q), `intact_check.py` and the style checks. | repo, app_prereg, verify_claims.py | ~half a day |
| C10 | Page budget: C1, C4 and C5 add about 1 to 1.5 pages to a paper at 25 of 25. Cut as in §4.3. | s3–s7 | text |
| C11 | Prof. Garg's and Dr. Singh's approval of the revised PDF. Garg's four points are answered except the CLIP reading (M3d) and Mistral `dare_ties` (R12). | — | — |

### 4.2 Major: strongly recommended

| ID | Action | Where | Cost |
|---|---|---|---|
| M1 | Re-run the first-evaluation-only rules (activation-Gram RegMean at α = 0.9, TSV-M, MaTS, diagonal Fisher, the exact interpolator) under the second evaluation, or split Table 3 by evaluation and soften the abstract. | s6.4, Table 3 | rules × cohorts; ~1 GPU-h per cohort per rule (8-cohort subset) |
| M2 | Stronger-adapter replication: pretrained base, lr around 2e-4, all linear modules, tasks the adapters clearly learn, 1 or 2 cohorts per kind, small rule set. Register first. | new subsection or supplement + one paragraph | ~10 to 20 GPU-h training + 2 to 4 units |
| M3 | WUDI: (a) lr × steps sweep (registered dose-response); (b) reproduce 85.2 on ViT-B/32 full-fine-tuning task vectors; (c) note the official settings in the supplement (C7); (d) record the WUDI diagnostics on the CLIP cohorts to test the 8× reading. | s6.3, s6.8, app_merging | (a) 8 cohorts × 4 merges, NLL + GSM8K; (b) 1 to 2 GPU-h; (d) minutes |
| M4 | Run Core Space merging (and LoRA-LEGO if code exists) on one cohort per kind per base. Core Space's own benchmark is a collapsed cohort. | s6.4, Table 3 | ~8 cohorts × 1 to 2 rules |
| M5 | Audit the benchmark cohorts of other merging papers where the weights are public: WUDI's Flan-T5-base GLUE and Qwen-14B (Twin-Merging) LoRAs; Core Space and KnOTS (done). | s5.3 or s6.3 | CPU only, plus downloads |
| M6 | Geometry on all LoRA modules, not eight `k_proj`. Report the per-module cosine distributions and κ per projection type. | s3.4, Fig 2b, app_details | CPU only |
| M7 | Statistics: cluster-bootstrap 95% CIs for every shared−independent difference (Fig 6, Table 3); state the multiple-comparison context; one-sided Fisher (D14). | s3.1, s6.4, Fig 6, app_merging | analysis only, from the existing per-example rows |
| M8 | TIES on Llama at a common scale: c = 1 and 2 on all six cohorts, GSM8K and HumanEval (D17). | s6.4 | 12 accuracy runs, ~2 to 3 GPU-h |
| M9 | Release the 24 main cohorts (and the Part F/Q adapters) on the Hugging Face Hub or Zenodo; revisit the 2026-11-12 decision. | declarations, README | upload ~3 to 5 GB |
| M10 | Add the Mistral scale-fragility reading for `dare_ties` (R12) and the amplification-over-κ evidence (R11) as labelled post-hoc observations. | s6.6, s7.2 | text |
| M11 | Background additions: federated exact aggregation, VeRA, data-driven inits (§2.8); optional geometry-only check of EVA/CorDA cohorts via PEFT. | s2.1, s2.2 | text; optional ~2 GPU-h |
| M12 | Cover letter: information-systems framing (R15). | cover_letter.md | text |

### 4.3 Minor: polish

| ID | Action | Where |
|---|---|---|
| m1 | Rename "our encoder" (it computes the exact minimum-norm interpolator; "encoder" suggests a network). | s6.4, Table 3, s7.1, supplement |
| m2 | One κ statistic (the median) in Tables 1 and 2 (D13). | s3.3, s3.4 |
| m3 | State the ridge relative to the Gram scale (R16). | s7.1 |
| m4 | Say that OLoRA, MiLoRA and rsLoRA collapse "by construction" (not measured). Only PiSSA and DoRA were measured. | s3.6, s7.1 |
| m5 | Mean-task excess as a robustness line next to the worst-task excess. | supplement |
| m6 | Move the AI-assistance sentence out of the middle of the setup paragraph to the end of §3.1 (keep it; JIIS requires it). | s3.1 |
| m7 | Mention T = 2 merges and diffusion-model LoRA as out of scope. | s7.3 |
| m8 | Say explicitly that "best of 20" is chosen on the reporting half and therefore flatters "best". | s6.7 |

### 4.4 Where the page budget can come from

The main text is 25 of 25 pages, with page 25 full. Candidates, about 1.2 pages in all:
- **§4.** Move proposition item 2 (the interpolator's form) and the 21-configuration agreement check to the supplement. Keep the scaling test and the out-of-sample law. About 0.4 page.
- **§6.5.** The paragraph on RegMean's shipped regulariser is already in the supplement (App. "Why RegMean's shipped regulariser…"). Reduce it to one sentence. About 0.25 page.
- **§5.1.** Shorten the median → max history to two sentences. About 0.15 page.
- **§1.** Compress the five contribution items. About 0.15 page.
- **§3.6.** Shorten the DoRA, rsLoRA and CLIP lines. About 0.1 page.
- **Fig 7** (decision) at 0.7 textwidth. About 0.1 page.
- **Table 3:** if M1 is not done, move its first-evaluation rows to the supplement.

### 4.5 Suggested order

1. Write one registration covering C6, plus any of M1, M2, M3a, M4 and M8 you choose. Commit it before any generator.
2. Launch the compute on `sanjay.g` (never `STUDENT-ACCOUNT`).
3. Meanwhile, do the text-only items: C1–C5, C7, C8, M6, M7, M10–M12 and the minor items.
4. When the results land, run the analyzers once and integrate them, including failed branches.
5. Cut to 25 pages, rebuild, then run `verify_claims.py` (extended), `intact_check.py` and the style checks.
6. Commit. Re-publish the public repo (your approval), update Table S-commits and rerun the ancestry checks. Rerun `make_submission.py`.
7. Send the PDF to Prof. Garg and Dr. Singh.
