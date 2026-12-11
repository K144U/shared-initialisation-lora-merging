#!/usr/bin/env python3
"""Why some task adapters do not beat their base model (co-author's point 2).

Reads the refs.json of the 24 second-evaluation units (results/phase3/twosided)
and, per base, compares the base model with the cohort's own GSM8K and Magicoder
adapters: accuracy, mean generated tokens, the share of GSM8K answers written in
the dataset's reference style (calculator annotations <<a*b=c>> and a final
"#### N"), the relative drop in NLL on the task's test half (examples 0-499,
overlap removed), and a lenient GSM8K accuracy (gold number among the numbers of
the answer's last line) as an indicator of how much the last-number scorer
penalises prose answers. Descriptive only; no prediction rests on it.

  PROJECT_ROOT=~/projects/rdmerge_v3 python analyze_weak_adapters.py
      -> results/phase3/weak_adapters.json
"""
from __future__ import annotations

import json
import os
import re
import statistics as st
from pathlib import Path

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[3]))
TS = ROOT / "results" / "phase3" / "twosided"
BASES = ["llama31_8b", "mistral_7b", "qwen25_7b", "yi15_9b"]
COHORTS = ["seed1", "seed2", "seed3", "indep1", "indep2", "indep3"]
NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
TEST = range(0, 500)


def norm(s):
    s = s.replace(",", "")
    try:
        v = float(s)
        return str(int(round(v))) if abs(v - round(v)) < 1e-9 else str(v)
    except ValueError:
        return s


def gsm_stats(rows):
    n = len(rows)
    lines = [(r["gen_text"].strip().splitlines() or [""])[-1] for r in rows]
    lenient = sum(r["gold"] in {norm(x) for x in NUM.findall(l)} for r, l in zip(rows, lines))
    return {"accuracy": sum(r["score"] for r in rows) / n,
            "mean_new_tokens": st.mean(r["n_new"] for r in rows),
            "share_hash": sum("####" in r["gen_text"] for r in rows) / n,
            "share_calc": sum("<<" in r["gen_text"] for r in rows) / n,
            "lenient_accuracy": lenient / n}


def he_stats(rows):
    n = len(rows)
    return {"accuracy": sum(r["score"] for r in rows) / n,
            "mean_new_tokens": st.mean(r["n_new"] for r in rows),
            "share_fenced": sum("```" in r["gen_raw"] for r in rows) / n}


def nll(recs, overlap):
    s = sum(r["nll_sum"] for i, r in enumerate(recs) if i in TEST and not overlap[i])
    k = sum(r["n"] for i, r in enumerate(recs) if i in TEST and not overlap[i])
    return s / k


def main() -> int:
    data = json.loads((ROOT / "data" / "twosided_eval.json").read_text())
    overlap = data["overlap"]
    out = {}
    for b in BASES:
        base_acc = json.loads((TS / f"{b}__seed1" / "refs.json").read_text())["acc"]["base"]
        row = {"base": {"gsm8k": gsm_stats(base_acc["gsm8k"]["rows"]),
                        "humaneval": he_stats(base_acc["humaneval"]["rows"])},
               "own": {}}
        for c in COHORTS:
            r = json.loads((TS / f"{b}__{c}" / "refs.json").read_text())
            row["own"][c] = {
                "gsm8k": gsm_stats(r["acc"]["own_gsm8k"]["rows"]),
                "humaneval": he_stats(r["acc"]["own_humaneval"]["rows"]),
                "nll_drop": {t: 1 - nll(r["own_nll"][t], overlap[t]) / nll(r["base_nll"][t], overlap[t])
                             for t in r["own_nll"]}}
        out[b] = row
        g = row["base"]["gsm8k"]
        print(f"{b}: base GSM8K {g['accuracy']:.3f} ({g['mean_new_tokens']:.0f} tok, "
              f"#### {g['share_hash']:.2f}, lenient {g['lenient_accuracy']:.3f}); "
              f"HE {row['base']['humaneval']['accuracy']:.3f}")
        for c, o in row["own"].items():
            g, h = o["gsm8k"], o["humaneval"]
            print(f"   {c}: own GSM8K {g['accuracy']:.3f} ({g['mean_new_tokens']:.0f} tok, "
                  f"#### {g['share_hash']:.2f}, << {g['share_calc']:.2f}, lenient {g['lenient_accuracy']:.3f}) "
                  f"HE {h['accuracy']:.3f} ({h['mean_new_tokens']:.0f} tok)  NLL drop "
                  + " ".join(f"{t} {v:.2f}" for t, v in o["nll_drop"].items()))
    (ROOT / "results" / "phase3" / "weak_adapters.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
