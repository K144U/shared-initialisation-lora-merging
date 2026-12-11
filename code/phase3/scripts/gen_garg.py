#!/usr/bin/env python3
"""Configs and manifests of notes/prereg_garg_2026-12-11.md (run on sanjay.g).

  python gen_garg.py smoke  -> 3 smoke cells (64-example training on the two
                               riskiest paths, an 8-example eval cell); outputs
                               under *_smoke, never read by the analyzer
  python gen_garg.py train  -> Part F (8) and Part Q (28) training configs,
                               links for the fixed cohorts, garg_train_manifest.json
  python gen_garg.py units  -> Part F: 8 run_cohort_cell.py units, garg_units_manifest.json
  python gen_garg.py eval   -> Part Q: 12 run_eval_cell.py cells, garg_eval_manifest.json

Templates are the committed training configs of the original tree, read only:
lora_seeds/<base>_<task>_seed1.yaml and lora_indep/<base>_<task>_indep1.yaml.
Every config differs from its template only in the fields its part names, the
base-model path (re-pointed at this tree) and its output paths.

  RDMERGE_ROOT=~/projects/rdmerge_v3 python code/phase3/scripts/gen_garg.py train
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("RDMERGE_ROOT", Path(__file__).resolve().parents[3]))
SRC = Path("/home/sanjay.g/projects/rdmerge/code/phase3/configs")   # read only
CFG = ROOT / "code" / "phase3" / "configs"
RES = ROOT / "results" / "phase3"
MODELS = {"llama31_8b": "Llama-3.1-8B-Instruct", "mistral_7b": "Mistral-7B-Instruct-v0.3",
          "qwen25_7b": "Qwen2.5-7B-Instruct", "yi15_9b": "Yi-1.5-9B-Chat"}
BUF = 50000
ADIRS = ["gsm8k", "alpaca", "magicoder", "flores"]          # adapter directory per task
NAME = {"gsm8k": "gsm8k", "alpaca": "alpaca", "magicoder": "magicoder", "flores": "translation"}
DATA_SEED = 20260518
LR = 5e-5

# Part Q: the cohorts of gen_training_regimes.py that the registration names
QBASE = "qwen25_7b"
TASK_SEED = {"gsm8k": 101, "alpaca": 102, "magicoder": 103, "flores": 104}
QCOHORTS = {   # name -> (init seed shared?, trainer seed shared?, overrides)
    "s_sast": (True, True, {}),
    "s_sait": (True, False, {}),
    "s_iast": (False, True, {}),
    "k_lr3": (True, True, {"train.lr": LR * 3}),
    "k_amult4": (True, True, {"train.lr_A_mult": 4.0}),
    "ki_lr3": (False, False, {"train.lr": LR * 3}),
    "ki_amult4": (False, False, {"train.lr_A_mult": 4.0}),
}

# Evaluation task configs of the Llama ablation's cells (eval_regimes), unchanged
EVAL_TASK = {
    "gsm8k": {"name": "gsm8k", "dataset": "openai/gsm8k", "config": "main", "split_train": "train",
              "split_eval": "test", "n_train": 7500, "n_eval": 1000, "prompt_field": "question",
              "answer_field": "answer"},
    "alpaca": {"name": "alpaca", "dataset": "yahma/alpaca-cleaned", "config": None,
               "split_train": "train", "split_eval": "train", "n_train": 7500, "n_eval": 1000,
               "prompt_field": "instruction", "answer_field": "output"},
    "magicoder": {"name": "magicoder", "dataset": "ise-uiuc/Magicoder-OSS-Instruct-75K",
                  "config": None, "split_train": "train", "split_eval": "train", "n_train": 7500,
                  "n_eval": 1000, "prompt_field": "problem", "answer_field": "solution"},
    "flores": {"name": "translation", "dataset": "wmt/wmt19", "config": "de-en",
               "split_train": "train", "split_eval": "validation", "n_train": 7500,
               "n_eval": 1000, "src_lang": "en", "tgt_lang": "de", "streaming": True},
}


def template(base: str, adir: str, arm: str) -> dict:
    p = (SRC / "lora_seeds" / f"{base}_{adir}_seed1.yaml" if arm == "shared"
         else SRC / "lora_indep" / f"{base}_{adir}_indep1.yaml")
    cfg = copy.deepcopy(yaml.safe_load(p.read_text()))
    cfg["base_model"] = str(ROOT / "models" / MODELS[base])
    if not (Path(cfg["base_model"]) / "config.json").exists():
        raise SystemExit(f"base model missing: {cfg['base_model']}")
    return cfg


def train_cell(cfg: dict, name: str, sub: str, adapter_dir: str, results: str) -> dict:
    cfg["output"] = {"adapter_dir": adapter_dir, "results_path": results}
    d = CFG / sub
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"{name}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return {"name": f"train_{name}",
            "cmd": f"python code/phase3/training/train_lora.py --config {p.relative_to(ROOT)}",
            "done": results, "min_free_gb": 45.0}


def part_f_cfg(base: str, cohort: str) -> dict:
    cfg = template(base, "flores", "shared" if cohort == "seed1fx" else "indep")
    cfg["task"]["stream_shuffle_buffer"] = BUF
    return cfg


def part_q_cfg(cohort: str, adir: str) -> dict:
    si, st, ov = QCOHORTS[cohort]
    cfg = template(QBASE, adir, "shared")
    init = 1 if si else TASK_SEED[adir]
    trainer = 1 if st else TASK_SEED[adir]
    cfg["seeds"] = {"global": trainer, "train": trainer, "init": init, "data": DATA_SEED}
    for k, v in ov.items():
        sec, key = k.split(".")
        cfg[sec][key] = v
    cfg["save_init_weights"] = True
    return cfg


def link_fixed() -> None:
    """seed1fx / indep1fx: the original three adapters, linked, plus the fixed one."""
    for base in MODELS:
        for src, dst in (("seed1", "seed1fx"), ("indep1", "indep1fx")):
            for adir in ADIRS[:3]:
                target = ROOT / "artifacts" / "lora" / base / adir / src
                link = ROOT / "artifacts" / "lora" / base / adir / dst
                if not (target / "adapter_model.safetensors").exists():
                    raise SystemExit(f"missing {target}")
                if link.is_symlink() or link.exists():
                    if link.resolve() != target.resolve():
                        raise SystemExit(f"{link} exists and is not a link to {target}")
                    continue
                link.symlink_to(target, target_is_directory=True)


def train() -> int:
    cells = []
    for base in MODELS:                                   # Part F first
        for cohort in ("seed1fx", "indep1fx"):
            cells.append(train_cell(
                part_f_cfg(base, cohort), f"F__{base}__flores__{cohort}", "lora_garg",
                f"artifacts/lora/{base}/flores/{cohort}",
                f"results/phase3/lora_train_garg/{base}_flores_{cohort}.json"))
    for cohort in QCOHORTS:
        for adir in ADIRS:
            cells.append(train_cell(
                part_q_cfg(cohort, adir), f"Q__{QBASE}__{adir}__{cohort}", "lora_garg",
                f"artifacts/lora_regimes/{QBASE}/{adir}/{cohort}",
                f"results/phase3/lora_train_garg/{QBASE}_{adir}_{cohort}.json"))
    if len(cells) != 36:
        raise SystemExit(f"expected 36 training cells, built {len(cells)}")
    # longest first inside each part, so the last job to finish is a short one
    order = {"magicoder": 0, "gsm8k": 1, "alpaca": 2, "flores": 3}
    f, q = cells[:8], sorted(cells[8:], key=lambda c: order[c["name"].split("__")[2]])
    link_fixed()
    (CFG / "garg_train_manifest.json").write_text(json.dumps(f + q, indent=1))
    print(f"wrote garg_train_manifest.json: {len(f)} Part F + {len(q)} Part Q; fixed cohorts linked")
    return 0


def units() -> int:
    cells = []
    for base in MODELS:
        for cohort in ("seed1fx", "indep1fx"):
            fx = ROOT / "artifacts" / "lora" / base / "flores" / cohort / "adapter_model.safetensors"
            if not fx.exists():
                raise SystemExit(f"missing {fx}: train Part F first")
            cells.append({"name": f"unit_{base}__{cohort}",
                          "cmd": f"python code/phase3/eval/run_cohort_cell.py --base {base} --cohort {cohort}",
                          "done": f"results/phase3/twosided/{base}__{cohort}/_DONE",
                          "min_free_gb": 40.0})
    (CFG / "garg_units_manifest.json").write_text(json.dumps(cells, indent=1))
    print(f"wrote garg_units_manifest.json: {len(cells)} units")
    return 0


def eval_cell(cohort: str, tag: str, method: str, kw: dict, root: Path, n_eval=None,
              out_dir="eval_garg") -> dict:
    specs = []
    for adir in ADIRS:
        d = root / adir / cohort
        if not (d / "adapter_model.safetensors").exists():
            raise SystemExit(f"missing {d}")
        tc = dict(EVAL_TASK[adir])
        if n_eval:
            tc["n_eval"] = n_eval
        specs.append({"name": NAME[adir], "dir": str(d), "task_cfg": tc})
    name = f"{QBASE}__{tag}__{cohort}"
    out = RES / out_dir / f"{name}.json"
    cfg = {"base_model": str(ROOT / "models" / MODELS[QBASE]), "method": method,
           "method_kwargs": kw, "max_seq_length": 1024, "seed": DATA_SEED, "min_free_gb": 30.0,
           "loader": "plain", "nll_tau_cache": str(RES / "nll_tau_cache_garg" / f"{QBASE}__{cohort}{'_smoke' if n_eval else ''}.json"),
           "output_path": str(out), "adapter_specs": specs}
    (CFG / out_dir).mkdir(parents=True, exist_ok=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    p = CFG / out_dir / f"{name}.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return {"name": name, "cmd": f"python code/phase3/eval/run_eval_cell.py --config {p.relative_to(ROOT)}",
            "done": str(out.relative_to(ROOT)), "min_free_gb": 30.0}


def evaluate() -> int:
    reg = ROOT / "artifacts" / "lora_regimes" / QBASE
    lora = ROOT / "artifacts" / "lora" / QBASE
    cells = []
    for c in ["s_sast", "s_sait", "s_iast", "indep1"]:
        root = lora if c == "indep1" else reg
        cells.append(eval_cell(c, "rm1em6", "regmean", {"ridge_lambda": 1e-6}, root))
        cells.append(eval_cell(c, "ta", "task_arithmetic", {}, root))
    for c in ["k_lr3", "k_amult4", "ki_lr3", "ki_amult4"]:
        cells.append(eval_cell(c, "rm1em6", "regmean", {"ridge_lambda": 1e-6}, reg))
    if len(cells) != 12:
        raise SystemExit(f"expected 12 eval cells, built {len(cells)}")
    (CFG / "garg_eval_manifest.json").write_text(json.dumps(cells, indent=1))
    print(f"wrote garg_eval_manifest.json: {len(cells)} cells")
    return 0


def smoke() -> int:
    cells = []
    # 1. streaming WMT19 with the shuffle buffer, on the largest base
    cfg = part_f_cfg("yi15_9b", "indep1fx")
    cfg["task"]["n_train"], cfg["task"]["n_eval"], cfg["train"]["epochs"] = 64, 8, 1
    cells.append(train_cell(cfg, "smoke_F_yi_flores", "lora_garg_smoke",
                            "artifacts/lora_garg_smoke/yi15_9b/flores/indep1fx",
                            "results/phase3/lora_train_garg_smoke/yi_flores.json"))
    # 2. init seed apart from the trainer seed, A's lr multiplier, A_0 saved, on Qwen
    cfg = part_q_cfg("ki_amult4", "gsm8k")
    cfg["seeds"]["train"] = cfg["seeds"]["global"] = 1         # the s_iast seed pattern too
    cfg["task"]["n_train"], cfg["task"]["n_eval"], cfg["train"]["epochs"] = 64, 8, 1
    cells.append(train_cell(cfg, "smoke_Q_qwen_gsm8k", "lora_garg_smoke",
                            "artifacts/lora_garg_smoke/qwen25_7b/gsm8k/q",
                            "results/phase3/lora_train_garg_smoke/qwen_gsm8k.json"))
    # 3. the old harness on Qwen, streaming translation eval, 8 examples per task
    c = eval_cell("indep1", "rm1em6", "regmean", {"ridge_lambda": 1e-6},
                  ROOT / "artifacts" / "lora" / QBASE, n_eval=8, out_dir="eval_garg_smoke")
    cells.append(c)
    (CFG / "garg_smoke_manifest.json").write_text(json.dumps(cells, indent=1))
    print(f"wrote garg_smoke_manifest.json: {len(cells)} cells")
    return 0


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    fn = {"smoke": smoke, "train": train, "units": units, "eval": evaluate}.get(stage)
    sys.exit(fn() if fn else (print(__doc__) or 2))
