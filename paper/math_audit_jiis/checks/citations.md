# Cited results checked against their sources (2026-12-16)

Read with a web-fetch agent; quotes under 15 words.

## WUDI-Merging (Cheng et al., arXiv 2503.08099, v2 of 11 Jun 2025)

- Eq. 19 is the loss with the regulariser: a sum over tasks of
  `(1/||tau_i||_F^2) ( ||(tau_m - tau_i) tau_i^T||_F^2 + omega ||tau_m - tau_i||_F^2 )`.
- Eq. 20 is its closed form:
  `tau_m = [sum_i ||tau_i||^-2 tau_i (tau_i^T tau_i + omega I)] [sum_i ||tau_i||^-2 (tau_i^T tau_i + omega I)]^-1`.
  This matches `code/phase3/merging/wudi.py` and E4.S7, which checks that the closed form is the stationary point.
- Eq. 21 is the loss without omega, minimised by gradient steps from tau^0 = sum_i tau_i (Algorithm 1).
- Section 4.1 states the optimiser and its settings: "we used Adam optimizer and set the learning rate to 1e-5";
  "The number of iterations is set to 300."
- The authors' code is at github.com/nathanielyvo/WUDI-Merging (branch main, no commit hash recorded).
  - `vit/wudi_main.py`: `torch.optim.Adam([merging_vector], lr=1e-5, weight_decay= 0)`, with `iter_num = 300`.
  - `nlp_roberta/lamassu.py`: Adam at `lr=2e-5`, also 300 steps.
  - app_merging.tex lines 41-49 says exactly this.
- Section 4.2 covers LoRA. It restores tau_i = B_i A_i and attributes the smaller gains to "the random
  initialization of LoRA". It gives no seed and does not describe how LoRA was initialised.
- Not read: Appendix A.8.3.

## RegMean (Jin et al., arXiv 2212.09849, v6 of 21 May 2025)

- Section 3.3 ("Reducing Non-Diagonal Items of Inner Product Matrices"): `G~ = alpha G + (1 - alpha) diag(G)`.
  The merge is `W_M = (sum G~_i)^-1 sum G~_i W_i`.
- The text gives alpha as "set as 0.9 most of the times".
- Section 4.3 gives 0.9 for all models except T5-base, where it is 0.1.
- So app_moved.tex lines 62-63 ("by default 0.9") matches the source.
