"""The analyzer on synthetic units with known answers, and its refusal rule."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

P = Path(__file__).resolve().parents[2] / "scripts" / "analyze_twosided.py"
spec = importlib.util.spec_from_file_location("analyze_twosided", P)
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

TASKS = ["gsm8k", "alpaca", "magicoder", "translation"]
OV = {t: [False] * 1000 for t in TASKS}


def nll(x):
    return {t: [{"nll_sum": 1.0 + x, "n": 1}] * 1000 for t in TASKS}


def acc(a, cut=0.0):
    return {t: {"accuracy": a, "cut_rate": cut, "mean_new_tokens": 100.0, "n": 500}
            for t in ("gsm8k", "humaneval")}


def write(root, fw_indep=0.4, wudi_dense_shared=0.05, cut=0.0, skip=None):
    for b in an.BASES:
        for arm, cs in an.ARMS.items():
            for c in cs:
                d = root / f"{b}__{c}"
                d.mkdir(parents=True)
                ra = {"own_gsm8k": acc(.7)["gsm8k"], "own_humaneval": acc(.6)["gsm8k"]}
                if c == "seed1":
                    ra["base"] = acc(.7)
                (d / "refs.json").write_text(json.dumps({"own_nll": nll(0), "acc": ra}))
                for r in an.RULES:
                    x, a = 0.2, 0.75
                    if r.startswith("fw_") and arm == "indep":
                        x, a = fw_indep, 0.4
                    if r == "dense_wudi_pub" and arm == "shared":
                        a = wudi_dense_shared
                    scaled = r.startswith("fw_") or r in ("mean", "ties", "dare", "dare_ties", "magprune")
                    sc = {1: nll(x), 2: nll(x + 1), 4: nll(x + 2)} if scaled else {1: nll(x)}
                    (d / f"{r}.json").write_text(json.dumps(
                        {"nll": sc, "selected": 1, "acc": {1: acc(a, cut)}}))
                if (b, c) != skip:
                    (d / "_DONE").write_text("x")


def run(root):
    return an.decide(*an.load(root, OV))


def test_all_predictions_hold(tmp_path):
    write(tmp_path)
    d = run(tmp_path)
    assert all(d[k]["holds"] for k in d), {k: v["holds"] for k, v in d.items()}
    assert abs(d["F2"]["gap"]["llama31_8b"]["factorwise"] - 0.2) < 1e-9


def test_each_prediction_can_fail(tmp_path):
    write(tmp_path, fw_indep=0.2, wudi_dense_shared=0.74, cut=0.2)
    d = run(tmp_path)
    assert not d["F2"]["holds"] and not d["F3"]["holds"]
    assert not d["W1"]["holds"] and not d["S1"]["holds"]
    assert d["F1"]["holds"] and d["W2"]["holds"] and d["S2"]["holds"]


def test_refuses_a_partial_read(tmp_path):
    write(tmp_path, skip=("yi15_9b", "indep3"))
    with pytest.raises(SystemExit, match="REFUSING"):
        an.load(tmp_path, OV)
