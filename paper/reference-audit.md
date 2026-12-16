# Reference audit: JIIS version (paper/jiis.tex and paper/jiis_supplement.tex)

Date: 2026-12-07. Written by the paper-done pass. Covers all 39 entries cited in the main
text. The supplement cites nothing.

## How the entries were checked

- `refcheck.py` (paper-done skill) looked up every entry in Crossref (by DOI, else by title) or arXiv.
- Conference papers without DOIs (ICLR, ICML, COLM, TMLR) are not in Crossref. They were
  checked with an OpenAlex title search (no API key and no e-mail address sent) and, where
  noted, on the venue page. DBLP returned a bot-check page and was not used.
- All 38 references of the earlier Neurocomputing version had already been checked one by one
  in commit 6b6105a. The two added since (`li2026atlas`, `domerging2025`) were read in full,
  as was WUDI-Merging (`cheng2025wudi`), whose method the paper reruns.
- "Checked against" says whether the citing sentence was compared with the abstract or with
  the full text of the source.

## What was fixed in this pass

0. **The earlier Zenodo preprint (`pathak2026rd`) is no longer cited.** The authors decided on
   2026-12-07 to treat this as a new paper. The four places that cited it (the introduction,
   Section 6.4, the former Section 7.3 and supplement App. B) were rewritten without it.

1. **arXiv numbers printed without dots.** Springer's `spbasic.bst` runs `remove.dots` on the
   journal field, so "arXiv:2406.01775" came out as "arXiv:240601775" in every arXiv entry.
   The JIIS copy of the style (`paper/jiis/spbasic.bst`) no longer strips dots from journal names.
   It also no longer prints the `eprint` field, which repeated the arXiv number and left a
   dangling comma after conference entries.
2. `domerging2025`: "Zheng, Shenghe and others" replaced by all eight authors from the arXiv record.
3. `zhang2023lorafa`: arXiv has since retitled the paper. The bib keeps the v1 title and now cites v1.
4. `unsloth2026`: the URL was printed twice; the duplicate `url` field was removed.

Nothing was found that changes what a citing sentence claims.

## Pass of 2026-12-16 (after the math audit and the rescale rewrite)

- `refcheck.py` was rerun on all 61 entries cited by the paper and the supplement. Every entry that does not resolve automatically (conference papers without DOIs, software, blog posts) is the same as in the rows below, which were checked by hand on 2026-12-07 and 2026-12-15.
- Two entries are new, both used in the supplement's proof of the relative eigenvalue bound: `horn2013matrix` and `haynsworth1968inertia`.
- Fixed: `horn2013matrix` year 2013 -> 2012 (Crossref issued date). The key keeps its old name.
- Changed use: `engl1996regularization` is now cited only for ill-posedness at coincidence (Section 2), as the math audit asked.

## Entries

| key | year | venue | what was checked / fixed | checked against | how it is used (first use) |
|---|---|---|---|---|---|
| `aharon2026audit` | 2026 | arXiv preprint arXiv:2611.10684 | arXiv record: authors, title and year match | abstract | s2_background: "[cite] audit public adapters for provenance before merging them for continual learning." |
| `buyukakyuz2024olora` | 2024 | arXiv preprint arXiv:2406.01775 | arXiv record: authors, title and year match | abstract | s2_background: "PiSSA [cite], OLoRA [cite] and MiLoRA [cite] compute A from the base weight." |
| `cao2026collapse` | 2026 | arXiv preprint arXiv:2603.09463 | arXiv record: authors, title and year match | abstract | s2_background: "[cite] report that parameter-space conflict metrics predict little about when merging fails." |
| `cheng2025wudi` | 2025 | Proceedings of the 42nd International Conference on Machine  | PMLR 267:10121-10143, checked on the PMLR page | full text | s1_intro: "Merge them into one model with a published method, WUDI-Merging [cite], run as its authors run it." |
| `della2024` | 2024 | arXiv preprint arXiv:2406.11617 | arXiv record: authors, title and year match | abstract | s2_background: "They include task arithmetic [cite], TIES [cite], DARE [cite], DELLA [cite] and the quantised TVQ [cite]." |
| `domerging2025` | 2025 | arXiv preprint arXiv:2505.15875 | arXiv record; 'and others' replaced by all eight authors (fixed) | full text | s2_background: "[cite] report that this costs accuracy." |
| `engl1996regularization` | 1996 | Kluwer Academic Publishers | Kluwer 1996 original edition; Crossref lists the 2000 reprint, so the year was kept | abstract | s2_background: "At coincidence, when tasks ask for different outputs on the same inputs, it is ill-posed in the sense of Hadamard [cite]." (wording changed 2026-12-16; still what the source defines) |
| `haynsworth1968inertia` | 1968 | Linear Algebra and its Applications 1(1):73-81 | Crossref DOI 10.1016/0024-3795(68)90050-5: authors, title, journal, volume, issue, pages and year match (added 2026-12-16) | abstract | app_theory (supplement): "By Haynsworth's inertia formula [cite] the number of eigenvalues of K below mu is ..." |
| `frankle2020lmc` | 2020 | Proceedings of the 37th International Conference on Machine  | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s2_background: "[cite] showed that networks trained from the same weights end in minima joined by a low-loss path." |
| `gargiulo2025tsv` | 2025 | Proceedings of the IEEE/CVF Conference on Computer Vision an | Crossref record matches authors, title, venue and pages (DOI 10.1109/cvpr52734.2025.01742, not added to the bib) | abstract | s1_intro: "Some act on the subspaces of the updates, by aligning them (KnOTS [cite]) or by whitening them (TSV-M [cite])." |
| `guo2025fedsalora` | 2025 | International Conference on Learning Representations (ICLR) | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s2_background: "Federated variants freeze A (FFA-LoRA [cite]) or share only A across clients (FedSA-LoRA [cite])." |
| `horn2013matrix` | 2012 | Cambridge University Press, 2nd edn | Crossref DOI 10.1017/CBO9781139020411: authors, title, edition and publisher match; year fixed from 2013 to 2012, the issued date in the record (22 Oct 2012). Ostrowski's theorem is in Section 4.5 of this edition (added 2026-12-16) | book, the theorem used | app_theory (supplement): "By Ostrowski's theorem [cite] they equal theta_k lambda_k(F^T F / T) ..." |
| `hu2022lora` | 2022 | International Conference on Learning Representations (ICLR) | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s1_intro: "We have since withdrawn that claim.} Low-rank adaptation (LoRA) [cite] makes it cheap to train many specialised versions of one base model." |
| `huang2024lorahub` | 2024 | Conference on Language Modeling (COLM) | COLM 2024, OpenAlex and the COLM proceedings | abstract | s1_intro: "Libraries such as PEFT [cite] and LoraHub [cite] also merge the two LoRA factors separately." |
| `ilharco2023task` | 2023 | International Conference on Learning Representations (ICLR) | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s1_intro: "Merging several of them gives one set of weights that serves all their tasks, without retraining and often without the training data [cite]." |
| `jin2023regmean` | 2023 | International Conference on Learning Representations (ICLR) | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s1_intro: "Merging several of them gives one set of weights that serves all their tasks, without retraining and often without the training data [cite]." |
| `kim2025tvq` | 2025 | Proceedings of the IEEE/CVF International Conference on Comp | Crossref record matches authors, title, venue and pages (DOI 10.1109/iccv51701.2025.01870, not added to the bib) | abstract | s2_background: "They include task arithmetic [cite], TIES [cite], DARE [cite], DELLA [cite] and the quantised TVQ [cite]." |
| `li2026atlas` | 2026 | arXiv preprint arXiv:2610.12728 | arXiv record; the citing sentence checked against the full text | full text | s2_background: "[cite] show that it is exact when the adapters share a factor." |
| `lorm2024` | 2025 | International Conference on Learning Representations (ICLR) | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s2_background: "RegMean++ [cite] and LoRM [cite] extend the closed form." |
| `lu2026geometry` | 2026 | Findings of the Association for Computational Linguistics: { | Crossref DOI record matches | abstract | s2_background: "[cite] study the representation geometry of LoRA merges." |
| `matena2022fisher` | 2022 | Advances in Neural Information Processing Systems (NeurIPS) | Crossref record matches authors, title, venue and pages (DOI 10.52202/068431-1287, not added to the bib) | abstract | s2_background: "Fisher merging [cite] weights each parameter by a diagonal Fisher estimate." |
| `meng2024pissa` | 2024 | Advances in Neural Information Processing Systems (NeurIPS) | Crossref record matches authors, title, venue and pages (DOI 10.52202/079017-3846, not added to the bib) | abstract | s1_intro: "The collapse also arises without a shared seed, from PiSSA initialisation [cite] and from training every task on from one adapter (Section~X)." |
| `neyshabur2020transfer` | 2020 | Advances in Neural Information Processing Systems | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s2_background: "[cite] found that models fine-tuned from one checkpoint stay in one basin." |
| `panariello2025core` | 2025 | Advances in Neural Information Processing Systems (NeurIPS) | Crossref record matches authors, title, venue and pages (DOI 10.52202/085713-2066, not added to the bib) | abstract | s5_prevalence: "A later merging paper [cite] uses that language cohort as its benchmark." |
| `peft2022` | 2022 | \url{https://github.com/huggingface/peft} | GitHub repository, answers | abstract | s1_intro: "Libraries such as PEFT [cite] and LoraHub [cite] also merge the two LoRA factors separately." |
| `regmeanpp2025` | 2026 | Transactions on Machine Learning Research (TMLR) | TMLR 2026, OpenReview record (published 2026-04-26) | abstract | s2_background: "RegMean++ [cite] and LoRM [cite] extend the closed form." |
| `stoica2025knots` | 2025 | The Thirteenth International Conference on Learning Represen | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s1_intro: "Some act on the subspaces of the updates, by aligning them (KnOTS [cite]) or by whitening them (TSV-M [cite])." |
| `sun2024ffalora` | 2024 | International Conference on Learning Representations (ICLR) | Crossref returned an unrelated paper; ICLR 2024 record found by OpenAlex title search | abstract | s2_background: "Federated variants freeze A (FFA-LoRA [cite]) or share only A across clients (FedSA-LoRA [cite])." |
| `tam2024mats` | 2024 | Transactions on Machine Learning Research (TMLR) | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s1_intro: "Its matrix is built from data in RegMean [cite] and MaTS [cite]." |
| `tang2026crowded` | 2026 | arXiv preprint arXiv:2604.16826 | arXiv record: authors, title and year match | abstract | s2_background: "[cite] find that interference in LoRA merges concentrates in a few shared directions of B." |
| `tian2024hydralora` | 2024 | Advances in Neural Information Processing Systems (NeurIPS) | Crossref record matches authors, title, venue and pages (DOI 10.52202/079017-0304, not added to the bib) | abstract | s2_background: "HydraLoRA [cite] uses one A for several B heads." |
| `unsloth2026` | 2026 | \url{https://github.com/unslothai/unsloth} | GitHub repository, answers; version 2026.5.2 as read in Section 5.2; duplicate URL removed (fixed) | abstract | s5_prevalence: "Unsloth [cite] (2026.5.2) gives get\_peft\_model a default random\_state of 3407." |
| `wang2025milora` | 2025 | Proceedings of the 2025 Conference of the Nations of the Ame | Crossref DOI record matches | abstract | s2_background: "PiSSA [cite], OLoRA [cite] and MiLoRA [cite] compute A from the base weight." |
| `wortsman2022soups` | 2022 | Proceedings of the 39th International Conference on Machine  | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s2_background: "[cite] showed that averaging such models improves accuracy." |
| `yadav2023ties` | 2023 | Advances in Neural Information Processing Systems (NeurIPS) | Crossref record matches authors, title, venue and pages (DOI 10.52202/075280-0310, not added to the bib) | abstract | s1_intro: "Examples are task arithmetic [cite], TIES [cite] and DARE [cite]." |
| `yu2024dare` | 2024 | Proceedings of the 41st International Conference on Machine  | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s1_intro: "Examples are task arithmetic [cite], TIES [cite] and DARE [cite]." |
| `zhang2023lorafa` | 2023 | arXiv preprint arXiv:2308.03303v1 | arXiv retitled later versions; the bib keeps the v1 title and cites v1 (fixed: arXiv:2308.03303v1) | abstract | s2_background: "LoRA-FA [cite] freezes a random A, which is shared only when the seed is." |
| `zhang2025lori` | 2025 | Conference on Language Modeling (COLM) | COLM 2025, OpenAlex and the COLM proceedings | abstract | s2_background: "LoRI [cite] and OSRM [cite] constrain the subspace of each task before training so that merges interfe" |
| `zhang2025osrm` | 2025 | Proceedings of the 63rd Annual Meeting of the Association fo | arXiv record: authors, title and year match | abstract | s2_background: "LoRI [cite] and OSRM [cite] constrain the subspace of each task before training so that merges interfere less." |
| `zheng2024llamafactory` | 2024 | Proceedings of the 62nd Annual Meeting of the Association fo | Crossref DOI record matches | abstract | s5_prevalence: "LLaMA-Factory [cite] sets the training seed, 42 by default, before the model is loaded." |
| `zhu2024asymmetry` | 2024 | Proceedings of the 41st International Conference on Machine  | not in Crossref (conference without DOIs); found by OpenAlex title search, authors, venue and year match | abstract | s2_background: "[cite] found that a random untrained A performs almost as well as a trained one." |

## Update 2026-12-15: reviewer audit (item C5) and the 25-page limit

The main paper now cites 52 entries and the supplement, which has its own reference list
since this update, cites 11. Twenty entries were added. Each was checked before it was cited:

| key | checked against | what it supports |
|---|---|---|
| `grattafiori2024llama3` | arXiv 2407.21783 (refcheck OK) | base model, Section 3.1 |
| `jiang2023mistral` | arXiv 2310.06825 (refcheck OK) | base model, Section 3.1 |
| `qwen2024qwen25` | arXiv 2412.15115; the group author "Qwen" replaced by the first listed authors, Yang A, Yang B, Zhang B, et al. | base model, Section 3.1 |
| `young2024yi` | arXiv 2403.04652; the group author "01.AI" replaced by Young A, Chen B, Li C, et al. | base model, Section 3.1 |
| `cobbe2021gsm8k` | arXiv 2110.14168 (refcheck OK) | GSM8K task, Section 3.1 and supplement App. E |
| `chen2021codex` | arXiv 2107.03374 (refcheck OK) | HumanEval, Section 3.1 |
| `taori2023alpaca` | GitHub citation block, URL answers | Alpaca task, Section 3.1 and App. E |
| `wei2024magicoder` | PMLR 235:52632-52657, authors from the PMLR v235 BibTeX | Magicoder task, Section 3.1 and App. E |
| `barrault2019wmt` | Crossref DOI 10.18653/v1/W19-5301, pp 1-61 (refcheck OK) | WMT19 task, Section 3.1 and App. E |
| `radford2021clip` | PMLR 139:8748-8763 | CLIP ViT-B/32, Section 6.7 |
| `liu2024dora` | PMLR 235:32100-32121 | DoRA, Section 3.6 |
| `kalajdzievski2023rslora` | arXiv 2312.03732 (refcheck OK) | rsLoRA, Section 3.6 |
| `hayou2024loraplus` | PMLR 235:17783-17806 | LoRA+, Section 3.5 |
| `zhou2023ifeval` | arXiv 2311.07911 (refcheck OK) | IFEval, supplement App. E |
| `popovic2015chrf` | Crossref DOI 10.18653/v1/W15-3049, pp 392-395 (refcheck OK) | chrF, supplement App. E |
| `kingma2015adam` | arXiv 1412.6980, whose comment says it appeared at ICLR 2015 | Adam in the WUDI procedure, supplement App. C |
| `narayan2018xsum` | Crossref DOI 10.18653/v1/D18-1206, pp 1797-1807 (refcheck OK) | XSum task, App. E |
| `bojar2014wmt` | Crossref DOI 10.3115/v1/W14-3302, pp 12-58 (refcheck OK) | WMT14 fr-en task, App. E |
| `conover2023dolly` | Databricks blog post of 11 April 2023, ten authors | Dolly task, App. E |
| `chaudhary2023codealpaca` | GitHub citation block, URL answers | CodeAlpaca task, App. E |

Each of these is cited only to name the model, dataset, metric or optimiser that was used,
so the abstract was enough to check the citing sentence.

Two changes of form were made to keep the main paper within 25 pages. Neither changes
what an entry identifies:

- The series "Proceedings of Machine Learning Research" is printed as "PMLR" (8 entries).
- Author lists of more than six names are cut to the first three and "et al.", as in
  Springer's own reference-style example. This applies to `hu2022lora`, `ilharco2023task`,
  `domerging2025`, `panariello2025core`, `cao2026collapse`, `zhu2024asymmetry`,
  `wortsman2022soups`, `lu2026geometry`, `taori2023alpaca` and `liu2024dora`.
  It undoes fix 2 above for `domerging2025`, which listed only one author before that fix.
