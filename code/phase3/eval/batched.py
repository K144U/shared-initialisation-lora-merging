"""Batched NLL and greedy generation for the plain transformers + PEFT loader.

The tokenisation, the prompt/answer split and the scorers are those of
run_eval_cell.compute_nll and downstream_metrics; only the batching is new.
Every generation also records how many tokens the model produced and whether it
ended the answer itself, which the old scorers did not.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch

from eval.downstream_metrics import (_run_humaneval_check,
                                     _strip_humaneval_completion,
                                     gsm8k_extract_answer, gsm8k_score)


def _encode_pair(tok, ex, max_len):
    user = [{"role": "user", "content": ex["prompt"]}]
    full = user + [{"role": "assistant", "content": ex["answer"]}]
    p = tok(tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True),
            add_special_tokens=False).input_ids
    f = tok(tok.apply_chat_template(full, tokenize=False, add_generation_prompt=False),
            add_special_tokens=False, truncation=True, max_length=max_len).input_ids
    return f, len(p)


@torch.no_grad()
def batched_nll(model, tok, data, max_len=1024, token_budget=12288, encoded=None):
    """[{"nll_sum", "n"}] per example; n = 0 when truncation left no answer."""
    dev = next(model.parameters()).device
    enc = encoded or [_encode_pair(tok, ex, max_len) for ex in data]
    out = [{"nll_sum": 0.0, "n": 0} for _ in enc]
    order = sorted((i for i, (f, p) in enumerate(enc) if p < len(f)),
                   key=lambda i: len(enc[i][0]))
    batches, cur = [], []
    for i in order:
        if cur and len(enc[i][0]) * (len(cur) + 1) > token_budget:
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    for b in batches:
        L = max(len(enc[i][0]) for i in b)
        ids = torch.zeros(len(b), L, dtype=torch.long)
        att = torch.zeros(len(b), L, dtype=torch.long)
        for k, i in enumerate(b):
            f = enc[i][0]
            ids[k, :len(f)] = torch.tensor(f)
            att[k, :len(f)] = 1
        ids, att = ids.to(dev), att.to(dev)
        logits = model(input_ids=ids, attention_mask=att, use_cache=False).logits
        for k, i in enumerate(b):
            f, p = enc[i]
            lo = logits[k, p - 1:len(f) - 1].float()      # predicts tokens p .. end
            tgt = ids[k, p:len(f)]
            s = torch.nn.functional.cross_entropy(lo, tgt, reduction="sum")
            out[i] = {"nll_sum": float(s), "n": int(tgt.numel())}
        del logits
    return out


def eos_ids(model, tok):
    e = model.generation_config.eos_token_id
    e = list(e) if isinstance(e, (list, tuple)) else [e] if e is not None else []
    if tok.eos_token_id is not None and tok.eos_token_id not in e:
        e.append(tok.eos_token_id)
    return e


@torch.no_grad()
def batched_generate(model, tok, prompts, max_new_tokens, batch_size=32):
    """[{"text", "n_new", "finished"}], greedy, left-padded, longest first."""
    dev = next(model.parameters()).device
    eos = eos_ids(model, tok)
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos[0]
    enc = [tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True),
               add_special_tokens=False).input_ids for p in prompts]
    out = [None] * len(enc)
    order = sorted(range(len(enc)), key=lambda i: -len(enc[i]))
    for s in range(0, len(order), batch_size):
        b = order[s:s + batch_size]
        L = max(len(enc[i]) for i in b)
        ids = torch.full((len(b), L), pad, dtype=torch.long)
        att = torch.zeros(len(b), L, dtype=torch.long)
        for k, i in enumerate(b):
            ids[k, L - len(enc[i]):] = torch.tensor(enc[i])
            att[k, L - len(enc[i]):] = 1
        gen = model.generate(input_ids=ids.to(dev), attention_mask=att.to(dev),
                             max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                             temperature=1.0, top_p=1.0, top_k=50,
                             repetition_penalty=1.0, pad_token_id=pad,
                             eos_token_id=eos, use_cache=True)[:, L:].tolist()
        for k, i in enumerate(b):
            n = next((j for j, t in enumerate(gen[k]) if t in eos), None)
            toks = gen[k] if n is None else gen[k][:n]
            out[i] = {"text": tok.decode(toks, skip_special_tokens=True),
                      "n_new": len(toks), "finished": n is not None}
    return out


def score_gsm8k(gens, data):
    return [{"score": gsm8k_score(g["text"], ex["answer"]),
             "pred": gsm8k_extract_answer(g["text"]),
             "gold": gsm8k_extract_answer(ex["answer"]),
             "n_new": g["n_new"], "finished": g["finished"], "gen_text": g["text"]}
            for g, ex in zip(gens, data)]


def humaneval_prompt(ex):
    return "Complete this Python function:\n\n" + ex["prompt"]


def score_humaneval(gens, data, timeout_s=10.0, workers=2):
    def one(pair):
        g, ex = pair
        t = g["text"]
        if "```python" in t:
            t = t.split("```python", 1)[1]
        if "```" in t:
            t = t.split("```", 1)[0]
        ok, err = _run_humaneval_check(ex["prompt"] + _strip_humaneval_completion(t),
                                       ex["test"], ex["entry_point"], timeout_s)
        return {"task_id": ex.get("task_id", ""), "score": int(ok), "err": "" if ok else err,
                "n_new": g["n_new"], "finished": g["finished"], "gen_raw": g["text"]}
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, zip(gens, data)))


def summarise(rows):
    n = max(1, len(rows))
    return {"accuracy": sum(r["score"] for r in rows) / n,
            "cut_rate": sum(not r["finished"] for r in rows) / n,
            "mean_new_tokens": sum(r["n_new"] for r in rows) / n, "n": len(rows)}
