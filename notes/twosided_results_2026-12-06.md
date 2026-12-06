# Results: factor-wise merges, dense WUDI and the GSM8K re-scoring

Registration: `notes/prereg_twosided_2026-12-02.md`. All 24 units finished on
2026-12-04 (last at about 17:05 IST), 504 rule files, every one stamped with code
commit `a74dbc3`. No unit was parked as failed. Nine units crashed eleven times on out-of-GPU-memory,
caused by other users' jobs on shared cards, and resumed from their saved rule
files; there was no other kind of crash. The analyzer ran once, on 2026-12-06,
after all units were complete.

- Summary: `results/phase3/twosided_summary.json` (copied from the cluster)
- Analyzer output: `results/phase3/analyze_twosided_1206.txt`
- Overlap mask: 339 Alpaca and 298 Magicoder evaluation rows left out of every NLL.

## Registered verdicts

| Prediction | Verdict | What the numbers say |
|---|---|---|
| F1 identity | **fails** | PEFT `linear` at c = 1 vs dense mean on shared cohorts: differences 0.023 to 0.109 nats, 0 of 12 within 0.02 |
| F2 reverse effect | **fails** | Factor-wise gap (indep minus shared) 0.110 Llama, 0.061 Qwen, 0.036 Mistral, 0.018 Yi: 2 of 4 bases reach 0.05 |
| F3 not one rule | **fails** | `linear`, `dare_linear`, `magnitude_prune` go the predicted way; `ties` and `dare_ties` do not |
| F4 accuracy | **fails** | PEFT `linear` is not 5 points below the product mean on independent cohorts (it is above it on 3 of 4 bases) |
| W1 dense WUDI | **holds** | Dense published WUDI is 16 to 66 GSM8K points lower on shared than on independent cohorts, on all 4 bases |
| W2 sum | **holds** | Dense plain sum: shared and independent within 5.2 points on all 4 bases |
| S1 cap | **fails** | Some runs above 0.10 accuracy still cut more than 5% of answers at 1024 tokens; they are listed in the summary (`S1.over_5pct_cut`). The cap is not raised again |
| S2 averaging | **fails** | On independent Llama cohorts rank-16 WUDI beats the product mean by 10.1 GSM8K points (0.697 vs 0.596); on the other three bases it does not |

## Branches, as registered

- **F1 fails:** "our description of the shared arm is wrong somewhere. No claim
  about factor-wise merges until it is explained." See the post hoc diagnosis below.
- **W1 holds and W2 holds:** the failure of WUDI on shared cohorts is not caused by our rank-16
  truncation, and the plain sum it starts from does not fail. The failure therefore comes from the solve.
  The paper's WUDI claim stands, now with dense numbers.
- **S1 fails** for the listed runs: each is reported with its cut rate.
- **S2 fails on Llama:** averaging is not the best baseline there, and the text must say so.
- The two-sided story ("a hidden seed decides which merges work") is **not**
  supported. The paper stays one-sided, as a corrected evaluation paper.

## Post hoc diagnosis of F1 (exploratory, not registered)

The registration's algebra treated the shared cohorts' `A` factors as identical.
They share an initial `A_0` but `A` is trained, so they drift apart. Measured on the
adapter files (24 sampled modules; script in the session scratchpad, `adrift.py`):

| Base, cohort | A spread (relative) | PEFT linear vs mean, relative weight error |
|---|---|---|
| Llama seed1 | 0.117 | median 0.209, max 0.405 |
| Llama indep1 | 0.866 | median 0.851 |
| Qwen seed1 | 0.110 | median 0.160, max 0.223 |
| Qwen indep1 | 0.866 | median 0.855 |

So on shared cohorts PEFT `linear` is close to the mean but not equal to it, which explains
F1's 0.02-nat tolerance being missed. The checks rule out the harness: product mean at c = 1
matches the dense mean within 0.015 nats on all 8 base-arm pairs.
At c = 1, PEFT `linear` is much worse on independent than on shared cohorts (worst excess 0.35
to 0.57 vs 0.16 to 0.25). The best scale removes most of that gap, which is why F2 fails.
This is exploratory and must be labelled as such if used.

## Other things the rewrite must handle

- On Llama the NLL-selected scale is c = 4 for the product mean, and its GSM8K (about 0.58)
  is far below the dense mean at c = 1 (about 0.79). Selecting scale by NLL can hurt accuracy.
- PEFT `dare_ties` at w = 1 collapses on shared cohorts (Mistral worst excess 5.9 nats,
  GSM8K 0.004). It is not part of any registered claim.
- Corrected base-model GSM8K (500 problems, 1024 tokens): Llama 0.778, Mistral 0.500,
  Qwen 0.852, Yi 0.792.
