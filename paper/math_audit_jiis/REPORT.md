# Math audit: "When LoRA Adapters Share an Initialisation: Subspace Collapse and Its Consequences for Merging" (JIIS version)

Audited on 2026-12-16. Scope: the main paper (`paper/jiis.tex`, body in `paper/jiis/s*.tex`) and the supplement (`paper/jiis_supplement.tex`, appendices `paper/jiis/app_*.tex`). The paper itself was not edited. Line numbers below refer to those files.

## Fixes applied (2026-12-16, at the user's request; not committed)

The ledger and the sections below describe the paper **before** these fixes. Sources were backed up first, to the session scratchpad (`backup_mathfix_1216`).

**Ridge sizes:**
- `code/phase3/scripts/regmean_published_default.py` now builds the mean Gram that the merges use, and was rerun with `--layers 4`, the stored sample.
  - The new result is `results/phase3/regmean_published_default.json`. The old summed-Gram result is kept as `regmean_published_default_summed_gram.json`.
  - The $\alpha$ condition numbers came out identical, as expected.
- Text changes:
  - `s6` now gives "about $1.6\times10^{-4}$, 60 to 70 times smaller than the $\lambda = 0.01$ that we recommend".
  - `app_moved` now gives $1.5$-$1.7\times10^{-4}$ and "about 38" at $\lambda = 0.01$, and says which Gram it uses.
- Figure S3 (`fig6_ridge.pdf`) was regenerated, with its lower y-limit lowered to 5.

**Other numbers and wording:**
- "3.9 to 126" became "The solvers built from the adapters have ratios of 1.8 to 126".
- Proposition 1 now:
  - defines $\|X\| = \max_t\|X_t\|_2$;
  - assumes $Tr \le d$ and general position;
  - states item 1 as $\kappa = (1+O(\|X\|^2))/\lambda^+_{\min}(\Sigma_X)$.

  The closing remark now says that item 1 holds with explicit constants.
- Item 3 "suggests" the scalar law, and the text states the same-shape assumption. The intro's "derived from it" became "suggested by it".
- Full-rank $B_t$ is now stated in `s5` (gauge) and `s6` (WUDI range, "the sum of the row spaces").
- `s2` now says ill-conditioned near coincidence, and ill-posed in Hadamard's sense only at coincidence.
- The $\lambda$ scale is now stated in `s6`: the mean Gram, with diagonal about $1.4\times10^{-3}$ at PEFT's scale. It is also in `s7`, `app_merging` (0.01 is about 7 times that diagonal; scale it for other initialisations) and `app_moved`.

**`app_theory`:**
- The relative bound and its proof replace the eigenvalue step.
- The bound is written with $\sigma^+_{\min}$.
- It explains why the consensus cost vanishes exactly.
- "within 0.3%" became "within 0.5%", and "explain" became "can explain".
- Two new references, both checked against Crossref: Horn and Johnson (2013), *Matrix Analysis*, 2nd edn; Haynsworth (1968), *Linear Algebra Appl.* 1:73-81.

**Build and package:**
- The main paper is 25 pages and the supplement 23. Both have 0 undefined references and 0 overfull boxes.
- `verify_claims.py` passes.
- `make_submission.py` had been failing since commit 059081a: the flat source missed `tab_seeds_qwen.tex`, an input nested inside a section file. It now follows nested inputs, and the package rebuilds.

## Bottom line

The ledger has 87 rows. Their statuses:

| Status | Rows |
|---|---|
| PROVEN-EXACT | 5 |
| TESTED | 50 |
| ARGUED | 7 |
| GAP | 8 |
| ERROR | 3 |
| GIVEN | 14 |
| PROVEN-FORMAL | 0 (no Lean) |

No result in the paper is false. Only five steps are proven exactly: the tilt identities, the block form of $\bar H$ and RegMean's $\alpha$ identity. Every other step was tested mechanically or argued.

One proof is broken:
- **Proposition 1, item 1** (the eigenvalue step in Appendix A). It bounds the error only up to an absolute $O(\|X\|^4)$, and that cannot control the smallest eigenvalue in the paper's own regime.
- The conclusion is still true. Below is a replacement: a two-sided relative bound. It passed a falsification search and a check at 120 digits.

Three ledger rows are minor errors:
- the range "3.9 to 126" in Section 6;
- two ridge sizes, in Section 6 and Appendix S-app:default, computed on a Gram $T = 4$ times larger than the one the merges use. The same mismatch shifts Figure 6.

None of the three changes a conclusion.

There are five smaller gaps, all wording or unstated assumptions:
- the scalar law is said to be "implied" by item 3;
- full-rank $B_t$ is assumed but not stated;
- the normalisation of $\lambda$ is not stated;
- "ill-posed in the sense of Hadamard" should be "ill-conditioned";
- $\sigma_{\min}$ should be $\sigma^{+}_{\min}$.

## Errors

### 1. The shipped regulariser is compared with the ridge on a Gram four times too large (Minor)

**Where:**
- main text: `s6_merging.tex` l.211-214 ("acts like an isotropic ridge of about $6\times10^{-4}$");
- supplement: `app_moved.tex` l.68-75 ("$5.8\times10^{-4}$ to $6.8\times10^{-4}$" and "$\lambda = 0.01$ brings the same layers to about $1.5\times10^{2}$");
- Figure 6 (`fig:ridge`).

**What is wrong.** The two numbers are computed on different Grams:
- The size analysis (`code/phase3/scripts/regmean_published_default.py` l.73) builds the **summed** Gram $G = \sum_t A_t^\top A_t$. Its docstring says the sum is taken "exactly as the merge builds it".
- The merges (`run_eval_cell.py` l.295 and `run_cohort_cell.py` l.163) pass weights $1/T$. So they add $\lambda$ to the **mean** Gram $\frac1T\sum_t A_t^\top A_t$ (`merging/regmean.py` l.152-177). All 30 RegMean configurations use the default $1/T$.

On the $\lambda$ axis of the merges, then, everything in the analysis is shifted by $T = 4$:

| quantity | as in the paper (summed Gram) | in the merges' convention (mean Gram) |
|---|---|---|
| ridge equivalent to $\alpha = 0.9$, from the Kaiming variance $1/(3d)$ | $5.79\times10^{-4}$ ($d=4096$), $6.61\times10^{-4}$ ($d=3584$) | $1.45\times10^{-4}$, $1.65\times10^{-4}$ |
| $\kappa(G + 0.01 I)$, synthetic collapsed Kaiming cohort ($d=4096$, $r=16$, $T=4$) | 146 | 37 |

The two rows of Figure 6 share an axis labelled "ridge $\lambda$", but they measure different things:
- the top row plots the merge, with $\lambda$ added to the mean Gram;
- the bottom row and the dotted line use the summed Gram.

The bottom row and the dotted line therefore sit a factor of 4 to the right of where they belong on the top row's scale.

**Is the result affected?** No. The condition numbers under $\alpha$ ($1.2$-$1.4\times10^3$ and $6.6$-$9.1\times10^3$) do not change when $G$ is scaled, so they stay correct. "Too weak" holds, and more strongly:
- the shipped $\alpha$ is 60 to 70 times weaker than $\lambda = 0.01$, not 15 to 17 times;
- "an order of magnitude too small" understates it, so "almost two orders of magnitude" would be accurate.

**Evidence:** `checks/E5_regmean_alpha.py` and its output `checks/E5_regmean_alpha.out.txt`.

**Fix.** Two options:
- recompute `regmean_published_default.py` with $G = \frac1T\sum_t A_t^\top A_t$, then update the two sentences and Figure 6;
- or keep the summed Gram, say so, and divide the merge's $\lambda$ by $T$ in the figure.

Also correct the docstring.

### 2. "The exposed solvers have ratios of 3.9 to 126" (Minor)

**Where.** `s6_merging.tex` l.169-170.

**What is wrong.** Table 3 (l.135-142) gives these NLL ratios:

| rule | ratios | Table 3 label |
|---|---|---|
| WUDI as published | 3.9 to 45.3 | "protected" |
| WUDI closed form | 6.1 to 126 | exposed |
| adapter-only RegMean | 1.8 to 68 | exposed |
| our encoder | 2.5 to 66 | exposed |
| TSV-M | 0.81 to 1.19 | exposed |

The solvers built from the adapters span 1.8 to 126. No reading of "the exposed solvers" gives 3.9 as the lower end. The sentence probably predates the 2026-09-23 re-run of adapter-only RegMean with the real $A^\top A$ Gram.

**Evidence:** `checks/N_numbers.out.txt` (row N5).

**Fix.** "The solvers built from the adapters have ratios of 1.8 to 126."

## Gaps

### 1. Proposition 1, item 1: the eigenvalue step does not control $\lambda^+_{\min}$ (the main finding)

**Where.**
- `app_theory.tex` l.25-38, "To leading order the remaining nonzero eigenvalues are those of the Schur complement ... $= \Sigma_X + O(\|X\|^4)$. Hence $\kappa(\bar H) \approx 1/\lambda^+_{\min}(\Sigma_X)$";
- item 1 of `prop:drift` (`s4_theory.tex` l.30-32).

**What is missing.** The block expansion is correct (P1.S1-S7: exact identities and remainder slopes of exactly 2, 3 and 4). It shows that each small eigenvalue equals one of $\Sigma_X$ up to an **absolute** error of $O(\|X\|^4)$. That bound says nothing about $\lambda^+_{\min}$ once $\lambda^+_{\min}(\Sigma_X) \lesssim \|X\|^4$, and that is the paper's own regime:

- **Table S-regimes:** $t^4\kappa$ is 18 to 563 on all eight cohorts. The error term the argument allows is 18 to 563 times the eigenvalue it should control (`checks/P1_item1.out.txt`, block A_regime).
- **Synthetic anisotropic cohorts** ($d=512$, $r=16$, $T=4$): $\|S - \Sigma_X\| / \lambda_{\min}(\Sigma_X)$ is $1.3\times10^3$ to $1.1\times10^4$, yet the eigenvalues still agree within 0.5%. The absolute argument fails while the claim holds.
- **An exact 3-dimensional example** ($r=1$, $T=2$; $W_0 = e_1$, $X_{1,2} = (0, x, \pm\delta)$):
  - $\kappa = (1+x^2)/\delta^2$ against the prediction $1/\delta^2$, so the relative error is $x^2$, however small $\delta$ is;
  - meanwhile $\|X\|^4/\lambda_{\min}$ ranges from 46 to 4570.

The remark in `s4_theory.tex` l.95-96 ("a leading-order expansion checked numerically, not a bound with explicit constants") is honest about the status. But "to leading order" has to be a **relative** statement for item 1 to give the $\kappa$ formula, and the proof never establishes that.

**Fix: a relative bound.** Notation:
- $\xi = \max_t\|X_t\|_2 < 1$ and $x = \|\bar X\|_2$;
- under Tr ≤ d and general position, $\bar H$ has $Tr$ nonzero eigenvalues and $\Sigma_X$ (on $V_0^\perp$) has $(T-1)r$.

Number the small ones in ascending order. Then

$$
L\,\lambda_k(\Sigma_X) \;\le\; \lambda_k(\bar H) \;\le\; \lambda_k(\Sigma_X), \qquad
L = \frac{1 - \xi^4/(1-\xi^2)}{(1+\xi^2)(1+x^2)},
$$

and the top $r$ eigenvalues of $\bar H$ lie in $[1/(1+\xi^2),\,1]$. Hence

$$
\frac{1}{1+\xi^2} \;\le\; \kappa(\bar H)\,\lambda^{+}_{\min}(\Sigma_X) \;\le\; \frac{(1+\xi^2)(1+x^2)}{1 - \xi^4/(1-\xi^2)} .
$$

This is a relative error of $O(\xi^2)$ however anisotropic $\Sigma_X$ is. The lower bound is informative for $\xi^2 < (\sqrt5-1)/2$ (that is, $\xi < 0.79$). With the consensus $W_0$, $x = O(\xi^3)$.

Proof sketch (four steps):
1. **Factorisation.** Let $F = [W_0+X_1,\dots,W_0+X_T]$, $C_t = (I+X_t^\top X_t)^{-1}$ and $D = \mathrm{blkdiag}(C_t^{1/2})$.
   - Then $\bar H = \frac1T F D^2 F^\top$, whose nonzero eigenvalues are those of $\frac1T D(F^\top F)D$.
   - Ostrowski's theorem (Horn and Johnson, Thm 4.5.9) gives $\lambda_k(DND) = \theta_k\lambda_k(N)$ with $\theta_k \in [\lambda_{\min}(D^2), \lambda_{\max}(D^2)] \subset [1/(1+\xi^2), 1]$.
   - The nonzero eigenvalues of $\frac1T F^\top F$ are those of $G = \frac1T FF^\top$.
2. **Block form.** In $\mathrm{col}(W_0)\oplus V_0^\perp$, $G = \begin{pmatrix} I & \bar X^\top\\ \bar X & \Sigma_X + \bar X\bar X^\top\end{pmatrix} = \mathcal{L}\,\mathrm{blkdiag}(I,\Sigma_X)\,\mathcal{L}^\top$ with $\mathcal{L} = \begin{pmatrix} I & 0\\ \bar X & I\end{pmatrix}$.
   - So $G$ has the spectrum of $K = \begin{pmatrix} P & \bar X^\top\Sigma^{1/2}\\ \Sigma^{1/2}\bar X & \Sigma\end{pmatrix}$, where $P = I + \bar X^\top\bar X \succeq I$.
3. **Haynsworth inertia.** For $\mu < 1$, the number of eigenvalues of $K$ below $\mu$ equals the number of negative eigenvalues of $S(\mu) = \Sigma^{1/2}Q(\mu)\Sigma^{1/2} - \mu I$, where $Q(\mu) = I - \bar X(P-\mu I)^{-1}\bar X^\top$.
   - *Upper bound:* $(P-\mu I)^{-1} \succeq P^{-1}$ gives $Q(\mu) \preceq (I+\bar X\bar X^\top)^{-1} \preceq I$, so $\lambda_k(K) \le \lambda_k(\Sigma_X)$.
   - *Lower bound:* $P - \mu I \succeq (1-\mu)P$ gives $Q(\mu) \succeq \frac{1/(1+x^2) - \mu}{1-\mu} I$. For $\mu \le \|\Sigma_X\| \le \xi^2$ this is at least $\frac{1 - \xi^4/(1-\xi^2)}{1+x^2} I$, so $\lambda_k(K) \ge \frac{1 - \xi^4/(1-\xi^2)}{1+x^2}\lambda_k(\Sigma_X)$.
   - *Top $r$:* by Cauchy interlacing the top $r$ eigenvalues of $K$ are at least $\lambda_{\min}(P) \ge 1$.
4. **Combine.** Put the $\theta_k$ of step 1 together with step 3, and use $\|\bar H\| \le 1$.

The checks behind this:
- A falsification search on seven shapes from $3\times1\times2$ to $9\times3\times3$ found only float64 near-ties.
- At 120 digits, every one of those cases satisfies the bound. In some sparse cases the upper bound is attained exactly (`checks/P1_bound_confirm_120.out.txt`).
  - The 60-digit run labels five cases "VIOLATED" because its excess of about $10^{-22}$ exceeds that run's $10^{-30}$ tolerance.
  - At 120 digits the same excess falls to about $10^{-82}$. It tracks the working precision, so it is rounding around exact equality, not a violation.
- On the synthetic $d = 512$ cohorts, every ratio $\lambda_k(\bar H)/\lambda_k(\Sigma_X)$ lies in $[L, 1]$.

I derived the bound from the statement alone. It was not reviewed by a second, independent agent.

The paper's measured agreement (0.9990 to 1.0005 over 21 configurations) is much tighter than this worst case.

### 2. "Item 3 implies a scalar law" (`s4_theory.tex` l.79-81; intro l.60-62, "derived from it")

**The problem.** Item 3 rescales the displacements of **one** cohort at a fixed shape. Across cohorts, $C_\kappa$ depends on that shape. At the same displacement size $\varepsilon$:
- isotropic synthetic cohorts give $\kappa \approx 5\times10^2$;
- anisotropic ones give $7.8\times10^5$ (`checks/E_synth_authors.out.txt`).

The law therefore needs a further assumption: changes to training alter the size of the displacements, not their shape. The 8-of-8 test is what supports the law (recomputed exactly in N5).

**Fix.** Write "suggests", or state the same-shape assumption.

### 3. Full-rank $B_t$ is used but never stated (A6)

Two claims rest on it:
- **`s5_prevalence.tex` l.44-46**, "No edit of the $A$ factors that keeps each adapter's behaviour can repair a cohort".
  - It holds when $\mathrm{rank}(B_t) = r$: then $B_tA' = B_tA$ forces $\mathrm{row}(A') = \mathrm{row}(A)$, so the only such edits are gauges.
  - Without full rank it fails. With $B_1 = \begin{pmatrix}1&0\\2&0\end{pmatrix}$, an edit of the second row of $A_1$ keeps $B_1A_1$ but moves the cosines with $A_2$ from $[1,1]$ to $[0,1]$ (`checks/E2_background.out.txt`, S6).
- **`s6_merging.tex` l.55-56**, "its range is the row space of the $A_t$".
  - The range is the sum of the row spaces of the $B_tA_t$. With full-rank $B_t$ that is the sum of the row spaces of the $A_t$.
  - The checked example has rank 12 of 12, and 11 when one $B_t$ loses a column (`checks/E4_wudi.out.txt`).

**Fix.** Add "with $B_t$ of full rank $r$", and write "the sum of the row spaces".

### 4. The normalisation of $\lambda$ is never stated (A7)

The ridge is an absolute constant added to the mean Gram of the raw $A$ factors. With PEFT's Kaiming initialisation, each entry has variance $1/(3d)$. The recommendation "start at $\lambda = 0.01$" (`s7_discussion.tex` l.22-24; `app_merging.tex` l.209) therefore depends on that scale. For adapters initialised at another scale (PiSSA, rsLoRA) the same $\lambda$ is a different relative ridge. Our own encoder is not affected: its ridge acts on the spectrum of $\bar H$, which has no scale.

**Fix.** State $\lambda$ relative to the mean diagonal or the top eigenvalue of the Gram, or say which Gram and which scale it refers to.

### 5. "Ill-posed in the sense of Hadamard" (`s2_background.tex` l.98-99)

For fixed tilts the problem is finite-dimensional, and its minimum-norm solution depends continuously on the data. It is ill-conditioned, not ill-posed. Existence fails only in the coincident limit, when the tasks disagree on shared inputs.

**Fix.** "ill-conditioned, and ill-posed in the limit of coincident subspaces".

### 6. $\sigma_{\min}(Y)$ should be $\sigma^{+}_{\min}(Y)$ (`app_theory.tex` l.38)

$Y$ has $Tr$ columns but rank $(T-1)r$, so $\sigma_{\min}(Y) = 0$ and $T/\sigma_{\min}(Y)^2$ is infinite as written.

## Support for each result

Weakest link per item, from `summary.md`:

| Item | What | Overall | Comment |
|---|---|---|---|
| E1 | tilt identities (`s4` l.8-22) | TESTED | Three identities proven exactly; $\tan\theta = \sigma(X)$ and the tilt bound survived falsification |
| E0 | $\tau_H$ is the minimum-norm least-squares interpolator (`s2` l.82-85) | TESTED | Exact interpolation needs a direct sum of the $V_t$, which the text supplies |
| E2 | background and collapse facts | GAP | Coincident and orthogonal limits, $\sqrt T$, gauge invariance, $\sqrt2$ and $O(T^2r^2d)$ all hold. The gap is E2.S6 (full-rank $B$); E2.S9 is wording |
| P1 | Proposition 1 | GAP | Items 2 and 3 tested, including the exact consensus case. Item 1 is true, but its proof step is the gap above |
| E3 | factor-wise merges (`s6` l.219-252) | TESTED | PEFT's linear merge recomputed through PEFT; LoraHub and identical-$A$ identities exact for $T = 2..6$ |
| E4 | WUDI (`s6` l.48-95) | GAP | Gradient, invisibility outside the row spaces and Eq. (20) all check, and Adam's leakage is illustrated. The gap is E4.S3 (full-rank $B$) |
| E5 | RegMean $\alpha$ and ridge size | ERROR | The $\alpha$ identity is proven exactly; the ridge sizes are off by $T$ |
| N1-N9 | numbers in the text | TESTED, except N6 (ERROR) | Percentages, counts, the Fisher and sign tests, the cohort permutation test (recomputed independently), the scalar-law table, the 27×, the 21 ratios and the slopes, the prevalence re-read |
| C1, C2, C5 | abstract, intro and s2 claims resting on Proposition 1 | GAP, via P1 | They become TESTED once the relative bound replaces P1.S8 (C1 is ARGUED on its own; see Assumptions, A5) |
| C3 | the ridge recommendation | ERROR, via E5 | The recommendation stands; the $\alpha$ comparison should be restated |
| C4 | "orders of magnitude" | TESTED | |

Steps verified in full (selected):
- **Tilts.** $W_0^\top X_t = 0$, the Gram $I + X^\top X$ and $A_t^\top = (W_0 + X_t)(W_0^\top A_t^\top)$ were proven in noncommutative algebra.
- **Blocks and orders.** The block formulas are exact. The remainder slopes are exactly 2, 3 and 4 (iso and aniso, three sizes). The Schur variance identity is exact for $T = 2..8$.
- **Item 2.** "Vanishes for the consensus choice" is exactly right:
  - the consensus $W_0$ spans an invariant subspace of $\bar H$, so it lies in $\mathrm{range}(\bar H)$ and the decoupled solution equals $\tau_H$ (measured relative error $10^{-11}$ to $10^{-13}$, although $\|\bar X\|$ reaches 0.037);
  - it is the cost that vanishes, not $\bar X$ itself ($\|\bar X\| = O(\xi^3)$).
- **Item 3.** $X_t(s) = sX_t' + O(s^2)$ (slope 2.00). Local slopes are $-2.000$ for $\kappa$ and $-1.000$ to $-1.007$ for the amplification.
- **Synthetic claims.**
  - The authors' script gives 0.997 to 1.000.
  - Other seeds reach 0.46% (isotropic, saved $W_0$), so "within 0.3%" depends on the seed. "Within 0.5%" holds for every seed tried.
  - $\kappa \sim 5\times10^2$ (iso) and $10^5$ to $10^6$ (aniso) hold.
- **Cited results:**
  - WUDI's Eq. (20) is the closed form our code implements: it is the stationary point of their Eq. (19).
  - Adam, $10^{-5}$ and 300 steps are in their Section 4.1 and in `vit/wudi_main.py`; their RoBERTa code uses $2\times10^{-5}$, as `app_merging.tex` says.
  - RegMean's $\alpha = 0.9$ default is in Jin et al., Sections 3.3 and 4.3; T5-base uses 0.1. See `checks/citations.md`.
- **PEFT's DARE rescaling** of both factors holds for PEFT 0.19.1, which produced the merges. In PEFT 0.18.1 the rescale is a no-op (the `torch.div` result is discarded). This is worth a version note for anyone reproducing the results.

## Assumptions

| Id | Assumption | Where used | Status |
|---|---|---|---|
| A1 | Shared start $A_t = A_0 + E_t$ | Proposition 1 | stated (`s4` l.8) |
| A2 | $W_0^\top A_t^\top$ invertible | tilt definition | stated (`s4` l.10-11) |
| A3 | $Tr \le d$, tilts in general position | rank of $Y$, number of nonzero eigenvalues, exact interpolation | stated in `app_theory` l.33-35 only, not in the proposition |
| A4 | $B_t$ fixed under $E_t \mapsto sE_t$, and the $B_t$ differ | item 3, amplification $\propto s^{-1}$ | implicit |
| A5 | Curvature modelled by projectors | all of Section 4; abstract "the matrix that some merges invert" | stated as a modelling choice. The merges invert Grams, whose measured conditioning is of the same order |
| A6 | $\mathrm{rank}(B_t) = r$ | `s5` l.44-46, `s6` l.55-56 | **used, never stated** (GAP) |
| A7 | $\lambda$ is absolute and added to the mean Gram of raw $A$ | ridge recommendation, Figure 6 | **never stated** (GAP) |
| A8 | PEFT's Kaiming init, variance $1/(3d)$ | $\sqrt2$ distance ratio, ridge sizes | true of PEFT 0.19.1 (`layer.py` l.269) |

## Notation and presentation

- In Proposition 1, $\|X\|$ is never defined. The checks read it as $\max_t\|X_t\|_2$.
- The amplification's norm is not named. The orthogonal value $T$ holds for every norm.
- In `app_theory.tex` l.52-54, "It costs a relative $O(\|\bar X\|)$, which vanishes for the consensus choice": what vanishes is the cost, not $\bar X$. One clause saying why ($W_0$ then lies in $\mathrm{range}(\bar H)$) would remove the ambiguity.
- The 27× extrapolation (`s4` l.90-92) is correct arithmetic ($\sqrt{768.1/1.55}/0.826 = 26.95$). It uses the law at $t \approx 22$, far outside the first-order range. It agrees with the $t = 15$ to $22.5$ measured on independent cohorts and reads fine as an illustration.
- "This is why uneven displacements explain the measured conditioning" (`app_theory` l.70-71) is consistent with the synthetic contrast. Nothing reported measures the trained displacements' anisotropy, so "can explain" is safer.

## Not checked

- **Lean.** Not installed (as instructed), so no step can reach PROVEN-FORMAL. No Lean statements were written.
- **Data-derived numbers** beyond those in N8, N9 and N4 were not recomputed from raw outputs:
  - NLL ratios, accuracies and condition numbers measured on real adapters;
  - the 13% displacement and the 0.1308 and 0.1303 figures;
  - the $\alpha$ condition numbers.

  N8 and N9 were checked against the stored result files (`drift_theory.json`, `new_cohorts_summary.json`, `public_merge_selection.json`, `prevalence_maxpair.json`). N4 was recomputed from `heur_tost_summary.json`.
- **WUDI, not read:** Appendix A.8.3 of the paper and the Twin-Merging repository (where its README says the Qwen-14B LoRA code lives).
- **Independent second check (skill step 6).** This was done by deriving the relative bound from the statement alone. No fresh subagent reviewed it.

## Environment and reruns

**Software:**
- Python 3.12.10
- numpy 2.4.6
- scipy 1.17.0
- sympy 1.14.0
- mpmath 1.3.0
- z3 5.5.0
- torch 2.10.0
- PEFT 0.18.1 locally; the cluster's PEFT 0.19.1 source was read, and excerpts are saved in `checks/peft_0.19.1_excerpts.txt`.

No Lean.

**Rerun.** From `paper/math_audit_jiis/checks/` (each script saves `<name>.out.txt` beside itself; `P1_item1.py` and `P1_bound_confirm.py 120` take several minutes):

```bash
for f in E1_tilt P1_blocks P1_item1 P1_item2_3 E2_background E3_factorwise E4_wudi \
         E5_regmean_alpha E6_gradient N_numbers N_data N_perm; do python -I $f.py; done
python -I P1_bound_confirm.py 120
cd .. && python -I build_ledger.py \
  && python -I ~/.claude/skills/paper-math-audit/scripts/ledger.py ledger.csv check \
  && python -I ~/.claude/skills/paper-math-audit/scripts/ledger.py ledger.csv summary > summary.md
```

`checks/E_synth_authors.out.txt` holds the summary lines of the authors' own `code/phase3/scripts/drift_theory_synthetic.py`, run locally.

**Files:**
- `ledger.csv`: one row per step;
- `summary.md`: status counts and weakest links;
- `build_ledger.py`: the ledger's source;
- `checks/`: every script, output and counterexample file.
