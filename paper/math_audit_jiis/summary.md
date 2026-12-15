## Status counts

| Status | Rows |
|---|---|
| PROVEN-FORMAL | 0 |
| PROVEN-EXACT | 5 |
| TESTED | 50 |
| ARGUED | 7 |
| UNCHECKED | 0 |
| GAP | 8 |
| ERROR | 3 |
| GIVEN | 14 |

Total rows: 87

## Support per result (weakest link)

| Item | Where | Weakest own row | Weakest dependency | Overall |
|---|---|---|---|---|
| A6 | s5_prevalence l.44-46; s6_merging l.55-56 | A6 (GAP) | none | **GAP** |
| A7 | s6_merging l.200; s7_discussion l.22-24; app_merging l.187-209 | A7 (GAP) | none | **GAP** |
| E1 | s4_theory l.10-16 | E1.S4 (TESTED) | none | **TESTED** |
| E0 | s2_background l.82-85 | E0.S1 (TESTED) | none | **TESTED** |
| E2 | s2_background l.91-93 | E2.S6 (GAP) | A6 (GAP) | **GAP** |
| C5 | s2_background l.94-97 | C5 (TESTED) | P1 (GAP) | **GAP** |
| E3 | s6_merging l.221-223 | E3.S1 (TESTED) | none | **TESTED** |
| E4 | s6_merging l.48-55 | E4.S3 (GAP) | A6 (GAP) | **GAP** |
| E5 | app_moved l.63-66 | E5.S3 (ERROR) | A7 (GAP) | **ERROR** |
| P1 | s4_theory l.24-38 (prop:drift) | P1.S8 (GAP) | E0 (TESTED) | **GAP** |
| N1 | s5_prevalence l.92-102; abstract; s1_intro l.65 | N1 (TESTED) | none | **TESTED** |
| N2 | s3 l.141; s1 l.48; s4 l.61-63; s6 l.28, l.171-176, l.226; app_merging l.88, l.113; app_campaign l.282 | N2 (TESTED) | none | **TESTED** |
| N3 | s6_merging l.304 | N3 (TESTED) | none | **TESTED** |
| N4 | app_merging l.84-92 | N4 (TESTED) | none | **TESTED** |
| N5 | s4_theory l.79-92; app_campaign l.10-33 | N5 (TESTED) | none | **TESTED** |
| N6 | s6_merging l.169-170 | N6 (ERROR) | none | **ERROR** |
| N7 | abstract; s6_merging l.71-74, l.195; Table 2 | N7 (TESTED) | none | **TESTED** |
| N8 | s4_theory l.58-77 | N8 (TESTED) | none | **TESTED** |
| N9 | s5_prevalence l.92-102 | N9 (TESTED) | none | **TESTED** |
| C1 | abstract l.12-14; s8_conclusion l.4-5 | C1 (ARGUED) | P1 (GAP) | **GAP** |
| C2 | s1_intro l.60-62 | C2 (TESTED) | P1 (GAP) | **GAP** |
| C3 | s7_discussion l.21-24; app_merging l.209 | C3 (ARGUED) | E5 (ERROR) | **ERROR** |
| C4 | s8_conclusion l.3 | C4 (TESTED) | N5 (TESTED) | **TESTED** |

Proven at every step and dependency: none.
Not proven: A6, A7, E1, E0, E2, C5, E3, E4, E5, P1, N1, N2, N3, N4, N5, N6, N7, N8, N9, C1, C2, C3, C4. The Overall column shows the strongest status each actually reached.

## Errors (3)

- `E5.S3` (s6_merging l.211-214; app_moved l.68-70; Figure 6 (fig:ridge)): Computed on the summed Gram sum_t A_t^T A_t (regmean_published_default.py l.73), while the merges add lambda to the mean Gram. On the merges' lambda axis the equivalent ridge is a factor T = 4 smaller: 1.45e-4 (d = 4096) and 1.65e-4 (d = 3584) from the Kaiming variance, against 5.79e-4 and 6.61e-4 for the sum. The two rows of Figure 6 share an x-axis labelled lambda, but the top row's lambda is added to the mean Gram (the merge) and the bottom row's and the dotted line's to the summed Gram: a shift by T = 4. The analysis script's docstring says the Gram is summed 'exactly as the merge builds it'; the merges (run_eval_cell.py, run_cohort_cell.py) pass weights 1/T. Minor: the conclusion stands and gets stronger. Evidence: checks/E5_regmean_alpha.out.txt.
- `E5.S4` (app_moved l.74-75): On the summed Gram (146 in the synthetic check). With lambda = 0.01 added to the mean Gram, as in the merges, kappa is about 37. Minor: shipped alpha is then 60 to 70 times weaker than lambda = 0.01, not 15 to 17 times. Evidence: checks/E5_regmean_alpha.out.txt.
- `N6` (s6_merging l.169-170): Table 3: WUDI published 3.9-45.3 (predicted 'protected'), closed form 6.1-126, adapter-only RegMean 1.8-68, encoder 2.5-66, TSV-M 0.81-1.19 (also labelled exposed). The solvers built from the adapters span 1.8 to 126. Probably left from before the 2026-09-23 re-run of adapter-only RegMean. Minor. Evidence: checks/N_numbers.out.txt.

## Gaps (8)

- `A6` (s5_prevalence l.44-46; s6_merging l.55-56): Used but never stated. Needed for 'no edit of the A factors that keeps each adapter's behaviour can repair a cohort' (E2.S6) and for 'its range is the row space of the A_t' (E4.S3); both fail for a rank-deficient B_t. Trained B_t are full rank in practice; state the assumption. Evidence: checks/E2_background.out.txt;checks/E4_wudi.out.txt.
- `A7` (s6_merging l.200; s7_discussion l.22-24; app_merging l.187-209): The normalisation is never stated. The code adds lambda to the mean Gram (weights 1/T in all 30 RegMean configs); the size analysis of app_moved uses the summed Gram. 'Start at lambda = 0.01' therefore depends on the scale of A (Kaiming variance 1/(3d) here) and means a different relative ridge for adapters initialised at another scale (PiSSA, rsLoRA). State lambda relative to the mean diagonal or the top eigenvalue of the Gram. Evidence: checks/E5_regmean_alpha.out.txt.
- `E2.S6` (s5_prevalence l.44-46): True when rank(B_t) = r: then B_t A' = B_t A forces row(A') = row(A), so every such edit is a gauge Q. False otherwise: with B_1 = [[1,0],[2,0]] the edit A_1 -> A_1' keeps B_1 A_1 and moves the cosines with A_2 from [1,1] to [0,1]. Fix: add 'with B_t of full rank r'. Evidence: checks/E2_background.out.txt;checks/E2_background.py.
- `E2.S9` (s2_background l.98-99): For fixed tilts the problem is finite-dimensional and its minimum-norm solution depends continuously on the data: it is ill-conditioned (large kappa), not ill-posed. Existence fails only in the coincident limit when tasks disagree. Suggest 'ill-conditioned, and ill-posed in the limit of coincident subspaces'.
- `E4.S3` (s6_merging l.55-56): The range is the sum of the row spaces of the B_t A_t, which equals the sum of the row spaces of the A_t only when every B_t has full rank (rank 12 of 12 with full-rank B; 11 when one B_t loses a column). Say 'the sum of the row spaces'. Evidence: checks/E4_wudi.out.txt.
- `P1.S8` (app_theory l.25-38; item 1 of prop:drift): The argument controls the eigenvalues only up to an absolute O(||X||^4). That cannot control lambda_min^+ when lambda_min^+(Sigma_X) is below ||X||^4, which is the paper's regime: t^4 kappa = 18 to 563 on Table S-regimes, and ||S - Sigma_X|| / lambda_min(Sigma_X) = 1.3e3 to 1.1e4 on synthetic anisotropic cohorts whose eigenvalues still agree to 0.5%. A 3x1x2 exact example has relative error x^2 while ||X||^4 / lambda_min = 46 to 4570. The conclusion is true: replace the step by P1.S9. Evidence: checks/P1_item1.out.txt.
- `P1.S10` (app_theory l.38): Notation: Y has Tr columns and rank (T-1)r, so sigma_min(Y) = 0. Read sigma_min^+(Y), the smallest nonzero singular value.
- `P1.S17` (s4_theory l.79-81): Item 3 rescales the displacements of one cohort at a fixed shape. Across cohorts the constants depend on the shape: at the same epsilon, isotropic and anisotropic synthetic cohorts give kappa 5.2e2 and 7.8e5. The law needs 'training changes the size of the displacements, not their shape'. Say 'suggests'; the 8-cohort test (N5) is what supports it. Evidence: checks/P1_item1.out.txt;checks/E_synth_authors.out.txt.

## Unchecked (0)

None.

