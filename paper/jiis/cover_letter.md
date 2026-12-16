# Cover letter, JIIS submission

Paste everything below the rule into the cover-letter field. The body is plain
text, because submission fields do not render markdown. Every number in it
appears in the manuscript (paper/jiis.tex, built 2026-12-15).

It answers the questions an editor is likely to raise first: "is this new?"
(paragraph 3, which is why Neurocomputing turned the earlier version away) and
"what should a reader do with it?" (paragraph 4). It does not mention earlier
submissions to other journals, which is not required. It does not mention the
earlier Zenodo preprint: the authors treat this as a new paper (decision of
2026-12-07).

## Abstract (plain text, for the submission form)

Copied from paper/jiis/abstract.tex on 2026-12-15; 248 words (JIIS: 150 to 250).

Merging low-rank adapters (LoRA) of one base model can fail without warning. On Llama-3.1-8B the published WUDI-Merging method scores 0.69 on the GSM8K benchmark for some sets of four adapters and 0.03 for others, trained on the same tasks with the same hyperparameters. One rarely reported detail decides which outcome a user gets: whether the adapters started from one random draw of the LoRA A factor or from independent draws. A single training seed gives a shared draw. So do the defaults of two popular fine-tuning libraries and PiSSA initialisation. With a shared draw the input subspaces of the adapters nearly coincide: their median principal cosine exceeds 0.99 on four models, against 0.05 for independent draws. A first-order theory explains why the matrix that some merges invert then becomes badly conditioned. An audit that reads only the adapter files finds this collapse in at least 18 of 45 public LoRA cohorts, six of which hold distinct tasks. We evaluated 20 merge rules on 24 cohorts, with scales chosen on held-out examples and no evaluation prompt seen in training. The least-squares merges we tested that are built from the adapters alone fail on collapsed cohorts, WUDI-Merging among them. Averaging and sparsifying merges are unaffected. So were data-built solvers in an earlier evaluation. Merges that combine the LoRA factors separately also depend on the initialisation, though not as we predicted. A collapsed audit verdict predicts that an adapter-built solver will fail; a separated one does not guarantee that it works.

Open before sending: Prof. Garg's agreement to submit to JIIS.

---

Dear Editor,

We submit "When LoRA Adapters Share an Initialisation: Subspace Collapse and Its Consequences for Merging" for consideration as a research article in the Journal of Intelligent Information Systems.

Low-rank adapters (LoRA) fine-tuned from one base model are routinely merged into a single model. Whether the adapters started from one random draw of the LoRA A factor or from independent draws is almost never reported. We show that this detail decides whether one class of merges works. The class includes a published data-free method, WUDI-Merging, run exactly as its authors run it: on Llama-3.1-8B it scores 0.03 on GSM8K when the adapters share a draw, against 0.69 when they do not. Run that way, it fails in the same way on all four base models we tested. A registered follow-up found that a smaller merge scale, chosen on held-out examples, repairs it on three of the four; the audit tells a user when the published scale is unsafe.

The paper is an evaluation and diagnosis study, not a new merging method. What it adds is knowledge a practitioner cannot get elsewhere. Users get the shared regime without choosing it: the defaults of Unsloth and LLaMA-Factory give every run the same initial A. PiSSA initialisation or training every task on from one adapter does the same without a shared seed. An audit that reads only the adapter files, in about a CPU minute, finds at least 18 of 45 public LoRA cohorts in this regime, six of them sets of distinct tasks. A short first-order theory explains why the operator a solver inverts becomes ill-conditioned. It predicts the conditioning of cohorts trained after its constants were fixed.

We took care that the merging results do not rest on an evaluation artefact. We re-evaluated 20 merge rules on 24 adapter cohorts with a generation limit of 1024 tokens and merge scales chosen on held-out examples. Every evaluation prompt seen in training was removed. Under this evaluation WUDI as published fails with and without rank truncation, while the plain sum of the updates from which it starts shows no such gap. The failure therefore lies in its solve. Averaging and sparsifying merges are unaffected; data-built solvers were unaffected in an earlier evaluation. In a comparison we added afterwards, plain averaging with equal weights stayed within 3 GSM8K points of the best of the 20 rules on every base model. Registered follow-ups retrain the one weak adapter on all four bases and repeat the seed ablation on a second base model. The practical message is simple: use averaging or a data-built solver; otherwise run the audit before a solver built from the adapters alone. A collapsed verdict predicts that such a solver will fail; a separated one does not make it safe.

We believe the work suits JIIS's readership in intelligent information systems and the reliable reuse of trained models. Every confirmatory test was registered before its compute ran. The paper reports the predictions that failed. One of them concerns merges that combine the LoRA factors separately, as the PEFT library does. The code, the audit script and the result summaries behind every number are public at https://github.com/K144U/shared-initialisation-lora-merging. A supplementary file gives the theory, the registrations and the full result tables.

The manuscript is not under review at any other journal.

Thank you for your consideration.

Sankalp Pathak (corresponding author), on behalf of Sanjay Garg and Piyush Kumar Singh
Department of Computer Science and Engineering
Jaypee University of Engineering and Technology, Guna, India
pathaksankalp04@gmail.com
