"""Greedy generation with slot refilling, for the plain transformers + PEFT loader.

A static batch runs until its longest answer ends. Here answers average 100 to 250
tokens and the limit is 1024, so one run-on answer kept 31 finished rows waiting.
This engine keeps `slots` rows: a finished row leaves the KV cache and the next
prompt takes its place. Every row sees exactly its own tokens (left padding is
masked, position ids count real tokens only), so the output is that of generating
each prompt alone, up to the bf16 rounding that any batching has.
tests/test_continuous.py checks equality with one-at-a-time generation.
"""
from __future__ import annotations

from collections import deque

import torch
from transformers import DynamicCache

from eval.batched import eos_ids


def _layers(cache):
    return cache.layers


def _pad_left(cache, n):
    if n > 0:
        for l in _layers(cache):
            l.keys = torch.nn.functional.pad(l.keys, (0, 0, n, 0))
            l.values = torch.nn.functional.pad(l.values, (0, 0, n, 0))


def _select(cache, idx, lead):
    for l in _layers(cache):
        l.keys = l.keys[idx, :, lead:]
        l.values = l.values[idx, :, lead:]


def _append(cache, other):
    for a, b in zip(_layers(cache), _layers(other)):
        a.keys = torch.cat([a.keys, b.keys], dim=0)
        a.values = torch.cat([a.values, b.values], dim=0)


class _Row:
    __slots__ = ("i", "toks")

    def __init__(self, i):
        self.i, self.toks = i, []


@torch.no_grad()
def continuous_generate(model, tok, prompts, max_new_tokens, slots=64, sync_every=8,
                        stats=None):
    """[{"text", "n_new", "finished"}] in the order of `prompts`. `finished` means
    the model ended the answer itself; n_new does not count the end token."""
    dev = next(model.parameters()).device
    eos = set(eos_ids(model, tok))
    enc = [tok(tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                       add_generation_prompt=True),
               add_special_tokens=False).input_ids for p in prompts]
    out = [None] * len(enc)
    # Longest prompts first keeps prefill padding small.
    queue = deque(sorted(range(len(enc)), key=lambda i: -len(enc[i])))
    rows, cache, mask, cur = [], None, None, None
    n_steps = n_prefill = 0

    def prefill(ids_list):
        L = max(len(x) for x in ids_list)
        ids = torch.zeros(len(ids_list), L, dtype=torch.long)
        m = torch.zeros(len(ids_list), L, dtype=torch.long)
        for k, x in enumerate(ids_list):
            ids[k, L - len(x):] = torch.tensor(x)
            m[k, L - len(x):] = 1
        ids, m = ids.to(dev), m.to(dev)
        pos = (m.cumsum(-1) - 1).clamp_min(0)
        c = DynamicCache()
        r = model(input_ids=ids, attention_mask=m, position_ids=pos, past_key_values=c,
                  use_cache=True, logits_to_keep=1)
        return c, m, r.logits[:, -1].argmax(-1, keepdim=True)

    while queue or rows:
        free = slots - len(rows)
        if queue and (not rows or free >= max(1, slots // 8)):
            take = [queue.popleft() for _ in range(min(free, len(queue)))]
            c, m, nxt = prefill([enc[i] for i in take])
            n_prefill += 1
            if not rows:
                cache, mask, cur = c, m, nxt
            else:
                a, b = mask.shape[1], m.shape[1]
                _pad_left(cache, b - a)
                _pad_left(c, a - b)
                mask = torch.nn.functional.pad(mask, (max(0, b - a), 0))
                m = torch.nn.functional.pad(m, (max(0, a - b), 0))
                _append(cache, c)
                mask, cur = torch.cat([mask, m]), torch.cat([cur, nxt])
            rows += [_Row(i) for i in take]
            fresh = len(take)
            first = nxt[:, 0].tolist()
            for r, t in zip(rows[-fresh:], first):
                r.toks.append(t)

        # `cur` is the newest token of every row, not yet in the cache
        block = []
        for _ in range(sync_every):
            pos = mask.sum(-1, keepdim=True)
            mask = torch.cat([mask, mask.new_ones(len(rows), 1)], dim=1)
            r = model(input_ids=cur, attention_mask=mask, position_ids=pos,
                      past_key_values=cache, use_cache=True, logits_to_keep=1)
            cur = r.logits[:, -1].argmax(-1, keepdim=True)
            block.append(cur)
            n_steps += 1
        for row, new in zip(rows, torch.cat(block, dim=1).tolist()):
            row.toks += new

        keep = []
        for k, row in enumerate(rows):
            end = next((j for j, t in enumerate(row.toks) if t in eos), None)
            if end is not None and end < max_new_tokens:
                toks, fin = row.toks[:end], True
            elif len(row.toks) >= max_new_tokens:
                toks, fin = row.toks[:max_new_tokens], False
            else:
                keep.append(k)
                continue
            out[row.i] = {"text": tok.decode(toks, skip_special_tokens=True),
                          "n_new": len(toks), "finished": fin}
        if len(keep) < len(rows):
            rows = [rows[k] for k in keep]
            if not rows:
                cache = mask = cur = None
                continue
            idx = torch.tensor(keep, device=dev)
            mask = mask[idx]
            lead = int((mask.cumsum(-1) == 0).sum(-1).min())   # pad columns common to all rows
            mask = mask[:, lead:]
            _select(cache, idx, lead)
            cur = cur[idx]
    if stats is not None:
        stats.update(decode_steps=n_steps, prefills=n_prefill)
    return out
