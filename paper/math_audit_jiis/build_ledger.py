"""Writes ledger.csv for the math audit of the JIIS paper (2026-12-16).

Locations: main paper files are paper/jiis/s*.tex, supplement files paper/jiis/app_*.tex.
Run:  python -I build_ledger.py   (from this folder)
"""
import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
C = "checks/"
rows = []


def add(id, location, claim, status, depends_on="", method="", evidence="", note=""):
    rows.append(dict(id=id, location=location, claim=claim, depends_on=depends_on, method=method,
                     status=status, evidence=evidence, note=note))


# ------------------------------------------------------------------ definitions
add("D1", "s2_background l.71-81 (eq:hbar)",
    "Cohort of T rank-r adapters (A_t,B_t); V_t = range(A_t^T); P_t its orthogonal projector; Hbar = (1/T) sum_t P_t",
    "GIVEN")
add("D2", "s2_background l.82-89",
    "tau_H = Dbar Hbar^+ with Dbar = (1/T) sum_t Delta W_t; kappa(Hbar) = largest over smallest nonzero eigenvalue; "
    "amplification = ||tau_H|| / ||Dbar||", "GIVEN",
    note="The norm in the amplification is not named in the text; the checks use Frobenius and spectral (E2.S3 holds for any norm).")
add("D3", "s4_theory l.8-22 (eq:tilt)",
    "W0 orthonormal basis of row(A0); P_perp = I - W0 W0^T; tilt X_t = P_perp A_t^T (W0^T A_t^T)^{-1}; "
    "D_t = Delta W_t; M_t = D_t (W0 + X_t)", "GIVEN")
add("D4", "s4_theory l.26-28",
    "Y = [X_1 - Xbar, ..., X_T - Xbar] in R^{d x Tr}; Sigma_X = (1/T) Y Y^T", "GIVEN")
add("D5", "s4_theory l.79-83; app_campaign Table S-regimes",
    "Scalar law: t = median spectral norm of the tilt; C_kappa = 768.1 and C_a = 11.28 fixed on four shared Llama-3.1-8B cohorts",
    "GIVEN")
add("D6", "s5_prevalence Algorithm 1 (l.11-33)",
    "Audit statistic: principal cosines = singular values of V_i^T V_j with orthonormal V_t; median over cosines and layers per pair; "
    "max over pairs; thresholds 0.9 and 0.5", "GIVEN")
add("D7", "s6_merging l.48-53 (eq:wudi)",
    "WUDI loss L(tau) = sum_t ||(tau - D_t) D_t^T||_F^2 / ||D_t||_F^2 with D_t = s B_t A_t", "GIVEN")
add("D8", "s6_merging l.193-216; app_moved l.61-66",
    "RegMean solve (sum_t w_t G_t + lambda I)^{-1}-type merge; adapter-only variant uses G_t = A_t^T A_t; "
    "shipped regulariser scales off-diagonal Gram entries by alpha; added isotropic ridge lambda", "GIVEN")

# ------------------------------------------------------------------ assumptions
add("A1", "s4_theory l.8", "Shared start: A_t = A0 + E_t for every adapter of a shared cohort", "GIVEN")
add("A2", "s4_theory l.10-11", "W0^T A_t^T is invertible", "GIVEN")
add("A3", "app_theory l.33-35", "Tr <= d and the tilts are in general position", "GIVEN",
    note="Stated in the appendix only; Proposition 1 itself does not list it.")
add("A4", "app_theory l.57-63; s4_theory l.69-70",
    "Under the rescaling E_t -> s E_t the B_t are held fixed, and they differ between tasks", "GIVEN",
    note="Implicit in 'rescale the displacements'; the amplification law also needs M_t != Mbar at s = 0.")
add("A5", "s2_background l.77-79",
    "Modelling choice: the curvature a solver inverts is represented by the projectors P_t", "GIVEN",
    note="The solvers of Section 6 invert Gram matrices (A_t^T A_t, D_t^T D_t) that weight directions by singular values; "
         "the theory is about Hbar.")
add("A6", "s5_prevalence l.44-46; s6_merging l.55-56",
    "rank(B_t) = r for every adapter", "GAP",
    evidence=C + "E2_background.out.txt;" + C + "E4_wudi.out.txt",
    note="Used but never stated. Needed for 'no edit of the A factors that keeps each adapter's behaviour can repair a cohort' "
         "(E2.S6) and for 'its range is the row space of the A_t' (E4.S3); both fail for a rank-deficient B_t. "
         "Trained B_t are full rank in practice; state the assumption.")
add("A7", "s6_merging l.200; s7_discussion l.22-24; app_merging l.187-209",
    "The ridge lambda is an absolute constant added to the mean Gram (1/T) sum_t A_t^T A_t of the raw adapter factors", "GAP",
    evidence=C + "E5_regmean_alpha.out.txt",
    note="The normalisation is never stated. The code adds lambda to the mean Gram (weights 1/T in all 30 RegMean configs); "
         "the size analysis of app_moved uses the summed Gram. 'Start at lambda = 0.01' therefore depends on the scale of A "
         "(Kaiming variance 1/(3d) here) and means a different relative ridge for adapters initialised at another scale "
         "(PiSSA, rsLoRA). State lambda relative to the mean diagonal or the top eigenvalue of the Gram.")
add("A8", "PEFT tuners/lora/layer.py (cluster PEFT 0.19.1, line 269)",
    "PEFT initialises A with kaiming_uniform_(a = sqrt 5): entries U(-1/sqrt d, 1/sqrt d), variance 1/(3d)", "GIVEN",
    evidence=C + "peft_0.19.1_excerpts.txt")

# ------------------------------------------------------------------ E1 tilts
dep = "D3;A1;A2"
add("E1.S1", "s4_theory l.10-16", "A_t^T = (W0 + X_t)(W0^T A_t^T), hence V_t = col(W0 + X_t)", "PROVEN-EXACT", dep,
    "noncommutative rewriting with W0^T W0 = I, P_perp = I - W0 W0^T, M^{-1} M = I", C + "E1_tilt.out.txt;" + C + "E1_tilt.py;" + C + "nc_rewrite.py",
    "The column space step uses that W0^T A_t^T is invertible (A2).")
add("E1.S2", "app_theory l.3", "W0^T X_t = 0", "PROVEN-EXACT", dep, "noncommutative rewriting",
    C + "E1_tilt.out.txt")
add("E1.S3", "app_theory l.7-8", "Gram of W0 + X_t is I + X_t^T X_t", "PROVEN-EXACT", dep, "noncommutative rewriting",
    C + "E1_tilt.out.txt")
add("E1.S4", "s4_theory l.17-18", "tan theta_i = sigma_i(X_t) for the principal angles between V_t and row(A0)", "TESTED", dep,
    "falsification search, 5 shapes up to 9x4, no counterexample", C + "E1_tilt.out.txt;" + C + "E1_S4_9x4.json",
    "Proof: an orthonormal basis of V_t is (W0+X)(I+X^T X)^{-1/2}, so the cosines are the singular values of (I+X^T X)^{-1/2}, "
    "i.e. 1/sqrt(1+sigma_i^2).")
add("E1.S5", "s4_theory l.19-20", "||X_t|| <~ ||E_t|| / sigma_min(A0)", "TESTED", dep,
    "falsification search on ||X||_2 <= ||E||_2 / (sigma_min(A0) - ||E||_2), 5 shapes", C + "E1_tilt.out.txt;" + C + "E1_S5_3x8.json",
    "Exact form: P_perp A^T = P_perp E^T and sigma_min(W0^T A^T) >= sigma_min(A0) - ||E||, valid for ||E|| < sigma_min(A0).")

# ------------------------------------------------------------------ E2 background, collapse, audit
add("E0.S1", "s2_background l.82-85",
    "tau_H = Dbar Hbar^+ is the minimum-norm minimiser of sum_t ||w P_t - D_t||^2, and reproduces every D_t on V_t when the V_t are independent",
    "TESTED", "D1;D2;A3", "zero gradient and no decrease under 400 perturbations; exact interpolation on d = 512 cohorts",
    C + "E2_background.out.txt;" + C + "P1_item2_3.out.txt",
    "Normal equations w Hbar = Dbar because D_t P_t = D_t. Exact interpolation needs the sum of the V_t to be direct (Tr <= d, general position); "
    "otherwise it is the least-squares compromise of l.91-93.")
add("E2.S2", "s2_background l.91-93", "Coincident subspaces: Hbar = P and tau_H = Dbar", "TESTED", "D1;D2",
    "numeric", C + "E2_background.out.txt", "Exact argument: Hbar = P, P^+ = P, Dbar P = Dbar.")
add("E2.S3", "s3_collapse l.135-136, l.160",
    "Mutually orthogonal subspaces: the nonzero eigenvalues of Hbar are 1/T and the amplification equals T", "TESTED", "D1;D2",
    "numeric, three sizes, Frobenius and spectral", C + "E2_background.out.txt",
    "Exact argument: Hbar^+ = T sum_t P_t on the range, so tau_H = sum_t D_t = T Dbar, for every norm.")
add("E2.S4", "s3_collapse l.144-147",
    "Identical subspaces: the stacked orthonormal bases [V_1 ... V_T] have r singular values sqrt(T) and the rest 0", "TESTED", "D1",
    "exact for T = 2, 3, 4 at small r; numeric at r = 16", C + "E2_background.out.txt",
    "General argument: [V ... V] = V [I ... I], whose nonzero singular values are sqrt(T).")
add("E2.S5", "s5_prevalence l.45-46",
    "Replacing A_t by Q A_t and B_t by B_t Q^{-1} leaves Delta W_t, the row space, the cosines and Hbar unchanged", "TESTED", "D1;D6",
    "numeric", C + "E2_background.out.txt")
add("E2.S6", "s5_prevalence l.44-46",
    "No edit of the A factors that keeps each adapter's behaviour can repair a cohort", "GAP", "A6;D6",
    evidence=C + "E2_background.out.txt;" + C + "E2_background.py",
    note="True when rank(B_t) = r: then B_t A' = B_t A forces row(A') = row(A), so every such edit is a gauge Q. "
         "False otherwise: with B_1 = [[1,0],[2,0]] the edit A_1 -> A_1' keeps B_1 A_1 and moves the cosines with A_2 from [1,1] to [0,1]. "
         "Fix: add 'with B_t of full rank r'.")
add("E2.S7", "s5_prevalence l.86-87, l.96-97",
    "For independent random draws the relative distance ||A_i - A_0|| / ||A_0|| is sqrt 2 = 1.414", "TESTED", "A8",
    "Monte Carlo at d = 512 to 4096", C + "E2_background.out.txt",
    "E||A_i - A_0||^2 = 2 E||A_0||^2 for i.i.d. zero-mean draws, and the norms concentrate as d grows.")
add("E2.S8", "s5_prevalence l.6-7", "The audit costs O(T^2 r^2 d) per layer", "TESTED", "D6",
    "symbolic operation count of Algorithm 1", C + "E2_background.out.txt",
    "Count T^2 d r^2 + T d r^2 + 5 T^2 r^3 - 5 T r^3; with r <= d the leading term is T^2 r^2 d.")
add("E2.S9", "s2_background l.98-99", "Near coincidence the problem is ill-posed in the sense of Hadamard", "GAP", "D1;D2",
    note="For fixed tilts the problem is finite-dimensional and its minimum-norm solution depends continuously on the data: "
         "it is ill-conditioned (large kappa), not ill-posed. Existence fails only in the coincident limit when tasks disagree. "
         "Suggest 'ill-conditioned, and ill-posed in the limit of coincident subspaces'.")
add("C5", "s2_background l.94-97", "The interpolator grows without bound as the tilts shrink", "TESTED", "P1;A4",
    "synthetic rescaling s -> 0", C + "P1_item2_3.out.txt",
    "Amplification grows as 1/s (slope -1.000 down to s = 0.01); needs the B_t to differ (A4).")
add("E2.S11", "s3_collapse l.50-53",
    "row(B A) lies in row(A); the gradient of f(W0 + s B A) in A is s B^T df/dW, which vanishes at B = 0 while the gradient in B does not",
    "TESTED", "", "exact SymPy computation for a generic polynomial loss at one size (3x2x4)",
    C + "E6_gradient.out.txt;" + C + "E6_gradient.py",
    "The general statement is the chain rule; the symbolic check is exact at one size.")
add("E2.S12", "s3_collapse l.53-59", "Hence A moves comparatively little (13% of its norm; 0.1308 and 0.1303)", "ARGUED", "",
    note="The gradient argument explains a slow start, not the final distance; the 13% figures are measurements, not rechecked here.")
add("E2.S13", "s5_prevalence Algorithm 1 l.21-22",
    "The singular values of V_i^T V_j are the cosines of the principal angles", "ARGUED", "D6",
    note="Standard (Bjorck and Golub 1973) for orthonormal V_i, V_j; also used implicitly in E1.S4.")

# ------------------------------------------------------------------ E3 factor-wise merges
add("E3.S1", "s6_merging l.221-223",
    "PEFT's linear add_weighted_adapter with weight w returns w s (sum_i B_i)(sum_j A_j)", "TESTED", "",
    "run through PEFT 0.18.1 add_weighted_adapter (same linear code path in 0.19.1)",
    C + "E3_factorwise.out.txt;" + C + "peft_0.19.1_excerpts.txt")
add("E3.S2", "s6_merging l.223-224", "LoraHub with coefficient c is the same rule with w = c^2", "TESTED", "",
    "exact noncommutative SymPy, T = 2..6", C + "E3_factorwise.out.txt", "General T: the scalar c commutes.")
add("E3.S3", "s6_merging l.224-225", "With identical A_t the rule is the mean merge at w = 1/T^2", "TESTED", "",
    "exact noncommutative SymPy, T = 2..6", C + "E3_factorwise.out.txt")
add("E3.S4", "s6_merging l.225-227, l.252", "With independent A_t it also contains the T(T-1) cross terms B_i A_j", "TESTED", "",
    "exact term count, T = 2..6", C + "E3_factorwise.out.txt",
    "General: T^2 products minus T diagonal ones. 'Mostly cross terms' (l.252) is a norm share, which is data.")
add("E3.S5", "s6_merging l.240-248; s7_discussion l.28-33",
    "PEFT applies DARE's rescaling to both factors", "TESTED", "", "source inspection",
    C + "E3_factorwise.out.txt;" + C + "peft_0.19.1_excerpts.txt;" + C + "peft_0.18.1_random_pruning.txt",
    "True for PEFT 0.19.1, which produced the merges. In PEFT 0.18.1 the rescale is a no-op (torch.div result discarded); "
    "worth a version note for reproduction.")

# ------------------------------------------------------------------ E4 WUDI
add("E4.S1", "s6_merging l.48-55", "grad L = 2 sum_t (tau - D_t) D_t^T D_t / ||D_t||^2", "TESTED", "D7",
    "central differences, 60 random cases", C + "E4_wudi.out.txt")
add("E4.S2", "s6_merging l.54-55", "The matrix of this least-squares problem is sum_t D_t^T D_t / ||D_t||_F^2", "TESTED", "D7",
    "follows from E4.S1", C + "E4_wudi.out.txt")
add("E4.S3", "s6_merging l.55-56", "For a LoRA update its range is the row space of the A_t", "GAP", "D7;A6",
    evidence=C + "E4_wudi.out.txt",
    note="The range is the sum of the row spaces of the B_t A_t, which equals the sum of the row spaces of the A_t only when every B_t has "
         "full rank (rank 12 of 12 with full-rank B; 11 when one B_t loses a column). Say 'the sum of the row spaces'.")
add("E4.S4", "s6_merging l.81-83; app_merging l.68-69",
    "The loss sees tau only through tau D_t^T, so components outside the row spaces are invisible", "TESTED", "D7",
    "numeric", C + "E4_wudi.out.txt")
add("E4.S5", "s6_merging l.83-85; app_merging l.71-73",
    "On (nearly) orthogonal row spaces the plain sum minimises the loss", "TESTED", "D7", "numeric, exact orthogonality",
    C + "E4_wudi.out.txt", "Exact for orthogonal row spaces (L = 8e-31); 'nearly' gives an approximate minimum.")
add("E4.S6", "app_merging l.63-64", "The starting sum has exactly T times the norm of the mean update", "TESTED", "D7",
    "numeric", C + "E4_wudi.out.txt", "Trivially sum_t D_t = T Dbar.")
add("E4.S7", "s6_merging l.89-91; app_merging l.75-80",
    "Adam scales each coordinate on its own, so its steps leave the row spaces; gradient descent does not", "TESTED", "D7",
    "synthetic illustration (d = 128, r = 8, T = 4)", C + "E4_wudi.out.txt",
    "Shared cohort: Adam leaves 36% of ||tau||^2 outside the row spaces, gradient descent 0. The paper presents this as a description, not a tested mechanism, which is accurate.")
add("E4.S8", "s6_merging l.56-59; app_merging l.41-49",
    "The published procedure (Adam, lr 1e-5, 300 steps from sum D_t) and the closed form of the authors' Eq. (20) with omega", "TESTED", "D7",
    "stationary-point check of the closed form; source check of the cited paper and code",
    C + "E4_wudi.out.txt;" + C + "citations.md",
    "The code's closed form is the stationary point of L + omega sum_t w_t ||tau - D_t||^2 (gradient 4e-16), which is Eq. 19 of arXiv 2503.08099v2; "
    "Eq. 20 is that closed form; Section 4.1 and vit/wudi_main.py give Adam, 1e-5, 300 steps; the RoBERTa code uses 2e-5, as app_merging says.")

# ------------------------------------------------------------------ E5 RegMean alpha and ridge size
add("E5.S1", "app_moved l.63-66",
    "alpha G + (1 - alpha) diag G = alpha (G + ((1 - alpha)/alpha) diag G)", "PROVEN-EXACT", "D8",
    "SymPy, symbolic entries; the identity is entrywise and both entry types (diagonal, off-diagonal) are covered",
    C + "E5_regmean_alpha.out.txt;" + C + "E5_regmean_alpha.py")
add("E5.S2", "app_moved l.64-65", "The overall factor alpha cancels in the solve", "TESTED", "D8", "numeric",
    C + "E5_regmean_alpha.out.txt", "(sum c G_t)^{-1} sum c G_t W_t is invariant under c > 0.")
add("E5.S3", "s6_merging l.211-214; app_moved l.68-70; Figure 6 (fig:ridge)",
    "On the adapter Grams the shipped alpha = 0.9 equals an isotropic ridge of 5.8e-4 to 6.8e-4 (main text: about 6e-4)", "ERROR", "D8;A7;A8",
    "code reading and Kaiming-variance computation", C + "E5_regmean_alpha.out.txt",
    "Computed on the summed Gram sum_t A_t^T A_t (regmean_published_default.py l.73), while the merges add lambda to the mean Gram. "
    "On the merges' lambda axis the equivalent ridge is a factor T = 4 smaller: 1.45e-4 (d = 4096) and 1.65e-4 (d = 3584) from the "
    "Kaiming variance, against 5.79e-4 and 6.61e-4 for the sum. The two rows of Figure 6 share an x-axis labelled lambda, but the top row's "
    "lambda is added to the mean Gram (the merge) and the bottom row's and the dotted line's to the summed Gram: a shift by T = 4. "
    "The analysis script's docstring says the Gram is summed 'exactly as the merge builds it'; the merges (run_eval_cell.py, "
    "run_cohort_cell.py) pass weights 1/T. Minor: the conclusion stands and gets stronger.")
add("E5.S4", "app_moved l.74-75", "A ridge of lambda = 0.01 brings the same layers to about 1.5e2", "ERROR", "D8;A7",
    "synthetic Kaiming collapsed cohort (d = 4096, r = 16, T = 4)", C + "E5_regmean_alpha.out.txt",
    "On the summed Gram (146 in the synthetic check). With lambda = 0.01 added to the mean Gram, as in the merges, kappa is about 37. "
    "Minor: shipped alpha is then 60 to 70 times weaker than lambda = 0.01, not 15 to 17 times.")
add("E5.S5", "app_moved l.70-74",
    "Under alpha the condition numbers are 1.2e3 to 1.4e3 (independent) and 6.6e3 to 9.1e3 (shared); the size is equal on both kinds within 0.5%",
    "ARGUED", "D8",
    note="kappa(alpha G + (1-alpha) diag G) is invariant to G -> G/T, so these values are unaffected by E5.S3; the values are data, not rechecked.")
add("E5.S6", "app_moved l.62-63", "RegMean scales the off-diagonal Gram entries by alpha, by default 0.9", "ARGUED", "",
    evidence=C + "citations.md",
    note="Checked against arXiv 2212.09849v6 Sections 3.3 and 4.3: alpha = 0.9 except T5-base (0.1).")

# ------------------------------------------------------------------ Proposition 1
pdep = "D3;D4;A1;A2;A3;E1"
add("P1.stmt", "s4_theory l.24-38 (prop:drift)",
    "To leading order in the tilt: (1) Hbar has r eigenvalues 1 - O(||X||^2) and (T-1)r equal to the nonzero eigenvalues of Sigma_X, so "
    "kappa(Hbar) ~ 1/lambda_min^+(Sigma_X); (2) tau_H ~ a W0^T + b with b = [M_t - Mbar] Y^+, a = Mbar - b Xbar; "
    "(3) under E_t -> s E_t, kappa ~ s^-2 and amplification ~ s^-1", "TESTED", pdep + ";A4",
    "falsification of the relative form, high-precision confirmation, synthetic cohorts, the authors' script",
    C + "P1_bound_confirm_120.out.txt;" + C + "P1_item1.out.txt;" + C + "P1_item2_3.out.txt;" + C + "E_synth_authors.out.txt",
    "True in the relative reading of P1.S9. Imprecise as stated: ||X|| is undefined (read max_t ||X_t||_2); Tr <= d and general position "
    "appear only in the appendix; 'leading order' must be relative for item 1 to imply the kappa formula.")
add("P1.S1", "app_theory l.7-11", "P_t = (W0 + X_t)(I + X_t^T X_t)^{-1}(W0 + X_t)^T", "TESTED", pdep,
    "numeric (deviation 6.7e-16)", C + "P1_blocks.out.txt",
    "Standard projector F (F^T F)^{-1} F^T with the Gram of E1.S3.")
add("P1.S2", "app_theory l.12-13", "C_t = (I + X_t^T X_t)^{-1} = I - X_t^T X_t + O(||X_t||^4)", "TESTED", pdep,
    "log-log slope of the remainder, 6 configurations", C + "P1_blocks.out.txt", "Slope 4.00 everywhere.")
add("P1.S3", "app_theory l.14-17", "Blocks H00 = (1/T) sum C_t, H10 = (1/T) sum X_t C_t, H11 = (1/T) sum X_t C_t X_t^T", "PROVEN-EXACT", pdep,
    "noncommutative rewriting with W0^T W0 = I, W0^T X_t = 0, P_perp = I - W0 W0^T (per t; the sum is linear)",
    C + "P1_blocks.out.txt;" + C + "P1_blocks.py;" + C + "nc_rewrite.py")
add("P1.S4", "app_theory l.18-21", "H00 = I - O(||X||^2), H10 = Xbar + O(||X||^3), H11 = (1/T) sum X_t X_t^T + O(||X||^4)", "TESTED", pdep,
    "log-log slopes, iso and aniso, 3 sizes", C + "P1_blocks.out.txt", "Slopes 2.00, 3.00, 4.00.")
add("P1.S5", "app_theory l.29-31", "(1/T) sum X_t X_t^T - Xbar Xbar^T = (1/T) sum (X_t - Xbar)(X_t - Xbar)^T", "TESTED", pdep,
    "exact noncommutative SymPy for T = 2..8", C + "P1_blocks.out.txt",
    "General T is the one-line expansion sum (X_t - Xbar)(X_t - Xbar)^T = sum X_t X_t^T - T Xbar Xbar^T.")
add("P1.S6", "app_theory l.27-32", "Schur complement S = H11 - H10 H00^{-1} H10^T = Sigma_X + O(||X||^4)", "TESTED", pdep,
    "log-log slope", C + "P1_blocks.out.txt", "Slope 4.00 in all 6 configurations.")
add("P1.S7", "app_theory l.33-36", "rank Y = (T-1)r under Tr <= d and general position; Hbar has Tr nonzero eigenvalues", "TESTED", pdep,
    "numeric ranks at 4 sizes", C + "P1_blocks.out.txt")
add("P1.S8", "app_theory l.25-38; item 1 of prop:drift",
    "To leading order the remaining nonzero eigenvalues of Hbar are those of S, hence kappa(Hbar) ~ 1/lambda_min^+(Sigma_X)", "GAP", pdep,
    evidence=C + "P1_item1.out.txt",
    note="The argument controls the eigenvalues only up to an absolute O(||X||^4). That cannot control lambda_min^+ when lambda_min^+(Sigma_X) "
         "is below ||X||^4, which is the paper's regime: t^4 kappa = 18 to 563 on Table S-regimes, and ||S - Sigma_X|| / lambda_min(Sigma_X) "
         "= 1.3e3 to 1.1e4 on synthetic anisotropic cohorts whose eigenvalues still agree to 0.5%. A 3x1x2 exact example has relative "
         "error x^2 while ||X||^4 / lambda_min = 46 to 4570. The conclusion is true: replace the step by P1.S9.")
add("P1.S9", "audit (suggested replacement for P1.S8)",
    "With xi = max_t ||X_t||_2 < 1 and x = ||Xbar||_2: L lambda_k(Sigma_X) <= lambda_k(Hbar) <= lambda_k(Sigma_X) for the (T-1)r small "
    "nonzero eigenvalues, L = (1 - xi^4/(1 - xi^2)) / ((1 + xi^2)(1 + x^2)); the top r lie in [1/(1 + xi^2), 1]; so "
    "kappa(Hbar) lambda_min^+(Sigma_X) lies in [1/(1 + xi^2), 1/L]", "TESTED", pdep,
    "proof sketch (Ostrowski, Haynsworth inertia) in REPORT.md; falsification on 7 shapes; 120-digit confirmation; synthetic d = 512",
    C + "P1_item1.out.txt;" + C + "P1_bound_confirm_120.out.txt;" + C + "P1_bound_confirm.py;" + C + "P1_bound_5x2x2.json",
    "Float64 'violations' near 1e-6 all hold at 120 digits; the upper bound is attained exactly in sparse cases (the excess is 1e-22 "
    "at 60 digits, labelled VIOLATED by that run's 1e-30 tolerance in P1_bound_confirm_60.out.txt, and 1e-82 at 120 digits: rounding "
    "around equality). The lower bound is "
    "informative for xi^2 < (sqrt 5 - 1)/2, i.e. xi < 0.79. Derived independently from the statement, not reviewed by a second agent.")
add("P1.S10", "app_theory l.38", "kappa(Hbar) ~ 1/lambda_min^+(Sigma_X) = T / sigma_min(Y)^2", "GAP", pdep,
    note="Notation: Y has Tr columns and rank (T-1)r, so sigma_min(Y) = 0. Read sigma_min^+(Y), the smallest nonzero singular value.")
add("P1.S11", "app_theory l.42", "Each update lies in its own row space: D_t = D_t P_t", "TESTED", pdep,
    "numeric (5e-16)", C + "P1_item2_3.out.txt", "Exact: A_t P_t = A_t.")
add("P1.S12", "app_theory l.42-50",
    "tau_H is the minimum-norm w in range(Hbar) with w (W0 + X_t) = M_t; with w = a W0^T + b the conditions read a + b X_t = M_t; "
    "b = [M_t - Mbar] Y^+ and a = Mbar - b Xbar satisfy all of them", "TESTED", pdep + ";E0",
    "numeric on 12 synthetic cohorts", C + "P1_item2_3.out.txt", "Constraint residuals 1e-15 to 1e-10.")
add("P1.S13", "app_theory l.50-54",
    "Dropping the coupling costs a relative O(||Xbar||), which vanishes for the consensus choice of W0", "TESTED", pdep,
    "numeric on 12 synthetic cohorts", C + "P1_item2_3.out.txt",
    "Relative error / ||Xbar|| <= 0.064 with a saved W0, and 1e-11 to 1e-13 with the consensus W0 although ||Xbar|| reaches 0.037: "
    "the consensus W0 spans an invariant subspace of Hbar, so it lies in range(Hbar) and the decoupled solution equals tau_H exactly. "
    "It is the cost that vanishes, not Xbar (||Xbar|| = O(xi^3), slope 3.00); worth saying so.")
add("P1.S14", "app_theory l.57", "Under E_t -> s E_t the tilts scale as X_t -> s X_t + O(s^2)", "TESTED", pdep + ";A4",
    "log-log slope of the remainder", C + "P1_item2_3.out.txt", "Slope 2.00.")
add("P1.S15", "app_theory l.57-58; item 3", "Sigma_X -> s^2 Sigma_X, so kappa ~ s^-2", "TESTED", pdep + ";A4",
    "local slopes on a synthetic cohort, s from 0.01 to 1", C + "P1_item2_3.out.txt;" + C + "N_data.out.txt",
    "Local slopes -2.000; registered dial -1.99987. Via P1.S9 the relative correction is O(s^2).")
add("P1.S16", "app_theory l.59-63; item 3",
    "M_t - Mbar is dominated by the differences between the B_t, so ||b|| ~ s^-1; ||b|| dominates ||tau_H|| while ||Dbar|| = O(1); "
    "hence amplification ~ s^-1", "TESTED", pdep + ";A4",
    "local slopes on a synthetic cohort", C + "P1_item2_3.out.txt;" + C + "N_data.out.txt",
    "Local slopes -1.000 to -1.007; registered dial -1.006. Needs the B_t to differ (A4).")
add("P1.S17", "s4_theory l.79-81", "Item 3 implies a scalar law kappa ~ C_kappa / t^2 and amplification ~ C_a / t across cohorts", "GAP",
    pdep + ";D5", evidence=C + "P1_item1.out.txt;" + C + "E_synth_authors.out.txt",
    note="Item 3 rescales the displacements of one cohort at a fixed shape. Across cohorts the constants depend on the shape: at the same "
         "epsilon, isotropic and anisotropic synthetic cohorts give kappa 5.2e2 and 7.8e5. The law needs 'training changes the size of the "
         "displacements, not their shape'. Say 'suggests'; the 8-cohort test (N5) is what supports it.")
add("P1.S18", "s4_theory l.90-92", "Reaching kappa = 1.55 would take a tilt 27 times the largest that any regime produced", "TESTED",
    pdep + ";D5", "arithmetic", C + "N_numbers.out.txt",
    "sqrt(768.1/1.55)/0.826 = 26.95. An extrapolation to t ~ 22, far outside the first-order range (P1.S9 needs xi < 0.79); "
    "consistent with t = 15 to 22.5 measured on independent cohorts. Fine as an illustration.")
add("P1.S19", "app_theory l.64-70",
    "Synthetic cohorts: the formulas match within 0.3%; anisotropic kappa ~ 1e5 to 1e6 against ~5e2 isotropic at the same epsilon", "TESTED",
    pdep, "the authors' script rerun locally; independent replication with other seeds",
    C + "E_synth_authors.out.txt;" + C + "P1_item1.out.txt",
    "The authors' seed gives ratios 0.997 to 1.000. Our independent replication with other seeds reaches 0.46% (isotropic, saved W0); "
    "'within 0.5%' holds for every seed we tried.")
add("P1.S20", "app_theory l.70-71", "This is why uneven displacements explain the measured conditioning", "ARGUED", pdep,
    note="The synthetic contrast shows that anisotropy can raise kappa by 1e3 at the same epsilon and that the measured kappa lies in between; "
         "it does not show that the trained displacements are anisotropic in this way. Consistent, not established.")

# ------------------------------------------------------------------ numbers
add("N1", "s5_prevalence l.92-102; abstract; s1_intro l.65", "17/45 = 37.8%, 18/45 = 40.0%, 17 + 27 + 1 = 45, 40 + 5 = 45", "TESTED", "",
    "exact arithmetic", C + "N_numbers.out.txt")
add("N2", "s3 l.141; s1 l.48; s4 l.61-63; s6 l.28, l.171-176, l.226; app_merging l.88, l.113; app_campaign l.282",
    "Counts: 9,216 cosines; 64 and 48; 56 and 28 comparisons; 52 + 4; 24 cohorts; 16 medians; 40 comparisons; 94; nine; T(T-1) = 12",
    "TESTED", "", "exact arithmetic", C + "N_numbers.out.txt")
add("N3", "s6_merging l.304", "One-sided Fisher exact p = 0.78", "TESTED", "", "exact hypergeometric sum",
    C + "N_numbers.out.txt", "p = 754/969 = 0.7781 for 5 of 6 against 11 of 13.")
add("N4", "app_merging l.84-92",
    "29 of 38 non-zero differences favour shared cohorts, sign test p = 0.0017; cohort permutation p = 0.007 for a mean lean of 0.7 points; "
    "all four bases lean the same way", "TESTED", "", "exact binomial; exact enumeration of 160,000 relabelings, own implementation",
    C + "N_numbers.out.txt;" + C + "N_perm.out.txt;" + C + "N_perm.py",
    "Recomputed from results/phase3/heur_tost_summary.json: p = 0.00166 and 0.00732, lean 0.741 points.")
add("N5", "s4_theory l.79-92; app_campaign l.10-33",
    "Scalar-law table: C_kappa/t^2 and C_a/t per regime; kappa within a factor 2 on 8 of 8, amplification within 1.25 on 7; range 1.2e3 to 5.5e4",
    "TESTED", "D5", "recomputed from C_kappa, C_a and t", C + "N_numbers.out.txt")
add("N6", "s6_merging l.169-170", "The exposed solvers have ratios of 3.9 to 126", "ERROR", "",
    "comparison with Table 3 (s6 l.135-142)", C + "N_numbers.out.txt",
    "Table 3: WUDI published 3.9-45.3 (predicted 'protected'), closed form 6.1-126, adapter-only RegMean 1.8-68, encoder 2.5-66, "
    "TSV-M 0.81-1.19 (also labelled exposed). The solvers built from the adapters span 1.8 to 126. Probably left from before the "
    "2026-09-23 re-run of adapter-only RegMean. Minor.")
add("N7", "abstract; s6_merging l.71-74, l.195; Table 2",
    "0.69 and 0.03 on GSM8K; ratios 3.9-45.3 and 1.8-68; GSM8K ranges; cosines > 0.99 against ~0.05", "TESTED", "",
    "comparison with the tables", C + "N_numbers.out.txt")
add("N8", "s4_theory l.58-77",
    "21 configurations with predicted/exact kappa in 0.9990-1.0005; slopes -2.00 and -1.01 inside the registered bands; "
    "kappa 2.7e4 -> 1.1e4 and amplification 61 -> 44 during training", "TESTED", "",
    "read from the stored results", C + "N_data.out.txt;" + C + "N_data.py",
    "Against results/phase3/campaign_2026-09/drift_theory.json and new_cohorts_summary.json; the data are not recomputed.")
add("N9", "s5_prevalence l.92-102",
    "First read 17 collapsed, 27 separated (median 0.076), 1 between (0.868); re-read: 40 readable within 0.003, one more collapsed, "
    "one indeterminate, none left the class; 18 of 45", "TESTED", "", "read from the stored results", C + "N_data.out.txt",
    "Against public_merge_selection.json (46 records; one Qwen2.5-VL cohort outside the 45) and prevalence_maxpair.json; "
    "the five unreadable cohorts keep their first class (one collapsed), which gives 17 + 1 = 18.")

# ------------------------------------------------------------------ claims resting on the theory
add("C1", "abstract l.12-14; s8_conclusion l.4-5",
    "A first-order theory explains why the matrix that some merges invert becomes badly conditioned", "ARGUED", "P1;A5",
    note="Rests on Proposition 1 (proof gap fixed by P1.S9) and on the projector model A5: the theory is about Hbar, the merges invert Grams. "
         "The measured Gram conditioning is of the same order (app_moved l.70-74), so 'explains' holds at the level of orders of magnitude.")
add("C2", "s1_intro l.60-62", "A scalar law derived from it predicts the conditioning of eight cohorts trained after its constants were fixed",
    "TESTED", "P1;N5", "8 of 8 within a factor 2", C + "N_numbers.out.txt",
    "'Derived from it' needs the same-shape assumption of P1.S17.")
add("C3", "s7_discussion l.21-24; app_merging l.209",
    "On a collapsed cohort use an isotropic ridge for the closed-form solvers, starting at lambda = 0.01; RegMean's shipped alpha is too weak",
    "ARGUED", "A7;E5", note="Empirical recommendation; the lambda scale is tied to the mean Gram of Kaiming-initialised A (A7). "
                            "'Too weak' holds, more strongly than app_moved says (E5.S3, E5.S4).")
add("C4", "s8_conclusion l.3", "The shared start changes the geometry of the cohort by orders of magnitude", "TESTED", "N5",
    "kappa 1.2e3 to 5.5e4 on shared cohorts against 1.55 on independent ones", C + "N_numbers.out.txt")

with open(HERE / "ledger.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["id", "location", "claim", "depends_on", "method", "status", "evidence", "note"])
    w.writeheader()
    w.writerows(rows)
print(f"wrote {len(rows)} rows")
