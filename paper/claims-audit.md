# Claims audit: JIIS version (paper/jiis.tex)

Date: 2026-12-07. Written by the paper-done pass. Paths are relative to the repository root.

## How the claims were checked

The claims fall into three groups. Each group has its own source of backing.

1. **Second evaluation** (Sections 6.2 to 6.6, the abstract and the Limitations). Every number is
   recomputed from `results/phase3/twosided_summary.json` and `results/phase3/twosided_percohort.json`
   by `paper/jiis/verify_claims.py`. Run it with `python paper/jiis/verify_claims.py`. It now
   makes 37 checks and all of them pass.
2. **First evaluation, geometry, theory and public cohorts** (Sections 3 to 5, the rows of Table 3
   marked with a dagger and Section 6.7). These numbers did not change in this pass. Each one is
   traced to its result file or verdict note in `notes/claims_ledger_2026-10-26.md`, and the two
   backing gaps recorded there were closed by the re-run of 2026-10-27.
3. **Did the rewrite keep the numbers?** `paper/jiis/intact_check.py <backup>` compares the
   numbers, citations, `\ref`s and `\label`s of the rewritten main text with the backup taken
   before the pass. The backup is in
   `C:\Users\patha\AppData\Local\Temp\claude\3b228d9c5b36f808\dd426256-8cde-4890-bba9-9a4b1f901d5e\scratchpad\backup_paperdone_1207\`.
   The result is listed below.

## Corrections made in this pass (results unchanged)

None of these changes a conclusion. Each one makes the text match the data.

| where | was | now | backing |
|---|---|---|---|
| Table 3, averaging row | GSM8K within 5 points in 26 of 28 | 27 of 28 | `verify_claims.py`, "Table 3 averaging row" |
| Section 7.4 and supplement App. F | "54 of the 532 GSM8K runs" had more than 5% of answers cut | 94 of 532 are cut, all of them merges. Forty score at most 0.10. The other 54 fail the registered S1 check, which covers only runs above 0.10 | `verify_claims.py`, the three cut-run checks; S1 is defined in `notes/prereg_twosided*.md`, line 107 |
| Section 6.5 and supplement App. F | shared-cohort A factors differ by "11%" | "11 to 12%" | the drift analysis on Llama and Qwen, added after the registered tests (supplement App. F) |
| Section 5.3 | "22 merging papers we cite" | "22 merging papers we checked" | not all 22 are in the bibliography |

## Number preservation after the rewrite

`intact_check.py` reports 593 numbers before the pass and 598 after. No citation key disappeared.
No `\ref` target disappeared and no `\label` was renamed.

- **Gone entirely:** `26`, the Table 3 correction above.
- **New:** `94`, `0.10`, `12` (the corrections above) and `1.4` (the most that a base model or adapter run was cut, now stated in Section 7.4); `fig:rules` (the new figure);
  `sec:conclusion` (the roadmap); eleven new subsection labels.
- **Fewer uses:** `13%`, `0.99`, `0.05`, `24` and one `48` each lost a duplicate. These were
  numbers stated twice in a long caption and again in the text. Each is still stated once where
  the claim is made.
- **Abstract:** "the published WUDI-Merging method scores 0.69 … and 0.03" rounds the 0.688 and
  0.029 of Section 6.3.

## Claims by section and their backing

| claim | where | backing |
|---|---|---|
| WUDI scores 0.688 or 0.029 on GSM8K on Llama, depending on the seed | 1, 6.3, abstract | `verify_claims.py`, dense WUDI GSM8K |
| median cosine 0.995 shared vs 0.047 independent; 16 of 64 eigenvalues near 1 | 1, 3.4, Fig. 1 | ledger, Section 3 |
| A moves 13% of its norm on both kinds of cohort (0.1308, 0.1303) | 3.2 | ledger, Section 3 |
| the initialisation seed alone decides the regime (Table 1) | 3.3 | registered seed ablation; ledger |
| no training change leaves the collapsed regime (median cosine 0.956 to 0.999) | 3.5 | registered campaign; the campaign table in the supplement |
| Unsloth and LLaMA-Factory defaults give one initial A | 5.2, 3.6 | source code at pinned versions; measured at 0.9996 and 0.9994 |
| first-order theory: ratio within 0.9990 to 1.0005 on 21 configurations; slopes -2.00 and -1.01 | 4.2 | registered theory predictions; ledger, Section 4 |
| the scalar law predicts kappa within a factor of 2 on 8 of 8 and the amplification within 1.25 on 7 | 4.2 | registered out-of-sample test; ledger |
| 17 of 45 (37.8%) public cohorts collapsed under the median; 18 of 45 (40.0%) under the maximum | 5.3, abstract | registered public-cohort audit; re-read note; ledger |
| only 6 of 18 collapsed public cohorts are tasks one might merge | 5.3 | unregistered reading, marked as such in the text |
| WUDI NLL ratios 16.9, 45.3, 5.8, 3.9; truncated within 0.027 of dense | 6.3 | `verify_claims.py` |
| the plain sum differs by at most 5.2 GSM8K points | 6.3 | `verify_claims.py` |
| averaging family: 52 of 56 within 5 points; ratios 0.90 to 1.47 | 6.4 | `verify_claims.py` |
| TIES on Llama: the exception comes from the scale (c=2 vs c=1) | 6.4 | `verify_claims.py` |
| adapter-only RegMean ratios 4.9, 68, 9.2, 1.8; ridge 0.01 lifts to 0.455, 0.625, 0.743 | 6.4 | `verify_claims.py` |
| data-built solvers, MaTS, Fisher and TSV-M results | 6.4, Table 3 (dagger) | first evaluation; ledger, Section 6 |
| PEFT linear: 0.35 to 0.57 vs 0.16 to 0.25 nats; 0.02 to 0.11 worse than the mean | 6.5 | `verify_claims.py` (registered F1) |
| PEFT linear within one point of averaging or better on independent GSM8K | 6.5 | `verify_claims.py` (new check: +0.187, -0.007, +0.033, +0.023) |
| PEFT dare_ties fails on shared cohorts on three bases | 6.5, 7.2 | `verify_claims.py` (new check) |
| averaging at 1/T within 3 GSM8K and 4.5 HumanEval points of the best rule | 6.6, 7.1, abstract | `verify_claims.py` (2.9 and 4.5); marked in the text as added after the registered analysis |
| WUDI beats averaging on independent Llama at the selected scale (0.697 vs 0.596) but not at 1/T (0.791) | 6.6 | `verify_claims.py` |
| the vision results (CLIP ViT-B/32) | 6.7 | first evaluation; ledger, Section 6 |
| Fisher's exact test, p = 0.78, on public cohorts | 6.8 | ledger; supplement App. against |
| the GSM8K adapter beats its base model on only one of four bases | 6.6, 7.4 | `verify_claims.py` |

## Claims softened in this pass

- Section 7.1 used to give orders ("use", "do not use"). It now gives recommendations backed by
  Sections 6.4 to 6.6.
- Section 6.6 called averaging "robust". It now says what the data show: averaging protects
  against failure but does not add accuracy.
- The paper makes no claim of being first or novel. The one comparative statement about the
  literature ("the one merging paper among 22 checked that releases LoRA cohorts") describes our
  own search and says so.

## Changes after the first report (2026-12-07)

- The personal sentence in Section 1 is now the authors' choice: "We met this problem in our own
  experiments. All our adapters had been created from one global seed. A merge method we were
  testing looked far better than it really was." It describes the audit that found the collapse.
- The earlier preprint is no longer cited (see `reference-audit.md`). Former Section 7.3, which
  withdrew two of its claims, is gone. The encoder is now introduced as a closed-form solver of
  our own (Section 6.4). No number changed.
- The supplement had the full pass. Its numbers were compared with a backup file by file; none
  was lost. The campaign appendix is generated with `python paper/nc/make_app_campaign.py --jiis`,
  which leaves the Neurocomputing output unchanged.
- Supplement App. E said the Alpaca and Magicoder evaluation rows overlap "the adapters'" training
  data. Only the shared cohorts saw them; the text now says so.

## Pass of 2026-12-16 (after the math audit and the rescale rewrite)

`python -I paper/jiis/verify_claims.py` now makes 50 checks, and all of them pass. The new checks cover
the claims added since 2026-12-07.

| claim | where | backing |
|---|---|---|
| Published WUDI's NLL ratio at the selected scale is 3.59, 0.89, 0.72 and 1.02; repaired on Mistral, Qwen and Yi | abstract, s1 contribution 4, Section 6.6, App. H | `results/phase3/rescale_summary.json`; `verify_claims.py` "published WUDI ratio", "repaired on Mistral, Qwen and Yi" |
| No GSM8K gap of published WUDI reaches 10 points after scaling | Section 6.6, App. H | same file; "no GSM8K gap ... reaches 10 points" |
| The closed form is repaired on all four bases (0.95 to 1.32) | Section 6.6, App. H | "closed form repaired on all four" |
| Adapter-only RegMean stays broken on Mistral (2.45) and Qwen (8.79) | abstract, Section 6.6, App. H | "adapter-only RegMean stays broken" |
| `dare_ties` is repaired on all four bases | Section 6.6, Section 7, App. H | "dare_ties repaired on all four bases" |
| Selected scales: shared 1/8 to 1/2, independent 1/2 or 1; smaller on shared cohorts in 14 of 16 pairs | Section 6.6, App. H | "selected scales", "smaller mean scale on shared cohorts" (the 14 of 16 is marked as made after the registered analysis) |
| R1 to R3 fail, R4 and R5 hold | App. H, Table S2 | "registered decisions"; `results/phase3/rescale_analyze.txt` |
| Reproduction gate: 0.00000 nats at c = 1 | App. H | "reproduction gate at c = 1" |
| On shared cohorts the mean excess is lowest at 1/8 to 1/2 in all 16 pairs and c = 1 is the worst of five in 11; on independent cohorts the lowest is at 1/2 or 1 and c = 1 is the worst in one pair | App. H, Figure S4 | three new checks; figure drawn from the same file by `paper/jiis/make_rescale_figure.py`. Marked as made after the registered analysis |
| Adapter-only RegMean as shipped (mean Gram) | Sections 2, 6 and app_merging | `results/phase3/regmean_published_default.json`, rerun on 2026-12-16 with `--layers 4` (math audit fix, commit 1046e4e) |
| Relative eigenvalue bound and its proof | supplement app_theory | `paper/math_audit_jiis/REPORT.md` and its checks; cites Horn and Johnson (Ostrowski) and Haynsworth (inertia), both checked in `reference-audit.md` |

Text changes in this pass did not change any number. `intact_check.py` against the backup taken
before the pass
(`C:\Users\patha\AppData\Local\Temp\claude\3b228d9c5b36f808\dd426256-8cde-4890-bba9-9a4b1f901d5e\scratchpad\backup_done_1216\`)
finds the same 649 numbers, 67 citations and 42 labels. The only new reference is the pointer
from Section 6.6 to Figure S4.

No claim was found without backing. Nothing in this pass was overstated against the data, so no
result or conclusion changed.
