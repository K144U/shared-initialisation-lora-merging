# Cover letter, JIIS submission

Paste everything below the rule into the cover-letter field. The body is plain
text, because submission fields do not render markdown. Every number in it
appears in the manuscript (paper/jiis.tex, built 2026-12-07).

It answers the questions an editor is likely to raise first: "is this new?"
(paragraph 3, which is why Neurocomputing turned the earlier version away) and
"what should a reader do with it?" (paragraph 4). It does not mention earlier
submissions to other journals, which is not required. It discloses the Zenodo
preprint, because a reviewer may find it.

Open before sending: Prof. Garg's agreement to submit to JIIS.

---

Dear Editor,

We submit "When LoRA Adapters Share an Initialisation: Subspace Collapse and Its Consequences for Merging" for consideration as a research article in the Journal of Intelligent Information Systems.

Low-rank adapters (LoRA) fine-tuned from one base model are routinely merged into a single model. Whether the adapters started from one random draw of the LoRA A factor or from independent draws is almost never reported. We show that this detail decides whether one class of merges works. The class includes a published data-free method, WUDI-Merging, run exactly as its authors run it: on Llama-3.1-8B it scores 0.03 on GSM8K when the adapters share a draw, against 0.69 when they do not, and it fails in the same way on all four base models we tested.

The paper is an evaluation and diagnosis study, not a new merging method. What it adds is knowledge a practitioner cannot get elsewhere. Users get the shared regime without choosing it: the defaults of Unsloth and LLaMA-Factory give every run the same initial A, and PiSSA initialisation or training every task on from one adapter does the same without a shared seed. An audit that reads only the adapter files, in about a CPU minute, finds at least 18 of 45 public LoRA cohorts in this regime. A short first-order theory explains why the operator a solver inverts becomes ill-conditioned, and predicts its conditioning on cohorts trained after its constants were fixed.

We took care that the merging results do not rest on an evaluation artefact. We re-evaluated 20 merge rules on 24 adapter cohorts with a generation limit of 1024 tokens, merge scales chosen on held-out examples, and every evaluation prompt seen in training removed. Under this evaluation WUDI fails with and without rank truncation, while the plain sum of the updates from which it starts shows no such gap, so the failure lies in its solve. Averaging, sparsifying and data-built merges are unaffected, and plain averaging with equal weights stays within 3 GSM8K points of the best of the 20 rules on every base model. The practical message is simple: use averaging or a data-built solver, or run the audit before a solver built from the adapters alone.

We believe the work suits JIIS's readership in intelligent information systems and the reliable reuse of trained models. Every confirmatory test was registered before its compute ran, and the paper reports the predictions that failed, including our prediction about merges that combine the LoRA factors separately, as the PEFT library does. The code, the audit script and the result summaries behind every number are public at https://github.com/K144U/shared-initialisation-lora-merging. A supplementary file gives the theory, the registrations and the full result tables.

One disclosure. An earlier preprint of ours is public on Zenodo (doi 10.5281/zenodo.21238820). It proposed a closed-form merge that the present manuscript tests as one of its methods, and the collapse was found in an audit of its code. The manuscript cites it and withdraws two of its claims. The manuscript is not under review at any other journal.

Thank you for your consideration.

Sankalp Pathak (corresponding author), on behalf of Sanjay Garg and Piyush Kumar Singh
Department of Computer Science and Engineering
Jaypee University of Engineering and Technology, Guna, India
pathaksankalp04@gmail.com
