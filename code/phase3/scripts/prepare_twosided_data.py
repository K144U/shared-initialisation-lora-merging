#!/usr/bin/env python3
"""Freeze the evaluation examples of notes/prereg_twosided_2026-12-02.md.

Uses load_task_split with the published task configs and seed, so the examples
and their order are those of every earlier cell. `overlap[t][i]` is True when
evaluation prompt i also occurs (whitespace-normalised) in the training slice
the adapters were trained on.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from training.data_loaders import load_task_split

SEED = 20260518
CFG = {
    "gsm8k": {"name": "gsm8k", "dataset": "openai/gsm8k", "config": "main", "split_train": "train",
              "split_eval": "test", "n_train": 7500, "n_eval": 1000,
              "prompt_field": "question", "answer_field": "answer"},
    "alpaca": {"name": "alpaca", "dataset": "yahma/alpaca-cleaned", "config": None,
               "split_train": "train", "split_eval": "train", "n_train": 7500, "n_eval": 1000,
               "prompt_field": "instruction", "answer_field": "output"},
    "magicoder": {"name": "magicoder", "dataset": "ise-uiuc/Magicoder-OSS-Instruct-75K",
                  "config": None, "split_train": "train", "split_eval": "train", "n_train": 7500,
                  "n_eval": 1000, "prompt_field": "problem", "answer_field": "solution"},
    "translation": {"name": "translation", "dataset": "wmt/wmt19", "config": "de-en",
                    "split_train": "train", "split_eval": "validation", "n_train": 7500,
                    "n_eval": 1000, "src_lang": "en", "tgt_lang": "de", "streaming": True},
}
HE = {"name": "humaneval", "dataset": "openai/openai_humaneval", "config": None,
      "split_train": "test", "split_eval": "test", "n_train": 0, "n_eval": 164,
      "prompt_field": "prompt", "answer_field": "canonical_solution"}


def norm(s):
    return " ".join(s.split())


def main():
    out = {"eval": {}, "overlap": {}, "seed": SEED, "task_cfg": CFG, "humaneval_cfg": HE}
    for t, c in CFG.items():
        tr, ev = load_task_split(c, seed=SEED)
        seen = {norm(r["prompt"]) for r in tr}
        out["eval"][t] = [{"prompt": r["prompt"], "answer": r["answer"]} for r in ev]
        out["overlap"][t] = [norm(r["prompt"]) in seen for r in ev]
        assert len(ev) == c["n_eval"], (t, len(ev))
        print(t, len(tr), len(ev), "overlap", sum(out["overlap"][t]), flush=True)
    _, he = load_task_split(HE, seed=SEED)
    assert len(he) == 164
    out["humaneval"] = he
    p = Path(os.environ["PROJECT_ROOT"]) / "data" / "twosided_eval.json"
    p.parent.mkdir(exist_ok=True)
    blob = json.dumps(out)
    p.write_text(blob)
    print("wrote", p, hashlib.sha256(blob.encode()).hexdigest()[:16])


if __name__ == "__main__":
    main()
