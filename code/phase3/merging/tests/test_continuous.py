"""eval/continuous.py must give each prompt the answer it gets when run alone, and
the GSM8K scorer must survive what broken merges write."""
from __future__ import annotations

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("peft")

from eval import batched as bt
from eval.continuous import continuous_generate
from eval.downstream_metrics import gsm8k_extract_answer, gsm8k_score
from merging.dense import applied, dense_updates
from merging.tests.test_twosided import Tok, tiny

PROMPTS = [("abcdefgh" * 4)[: 3 + (7 * k) % 29] + str(k) for k in range(23)]


def varied_eos(pm, tok, cap):
    """An end token that gives short, long and capped answers, so refilling and
    cache trimming are both exercised."""
    pm.generation_config.eos_token_id = 2
    free = [bt.batched_generate(pm, tok, [p], cap)[0]["text"].split() for p in PROMPTS]
    best = None
    for cand in range(3, 64):
        ends = [x.index(str(cand)) if str(cand) in x else cap for x in free]
        capped = sum(e == cap for e in ends)
        spread = len(set(ends))
        if 2 <= capped <= len(PROMPTS) - 5 and (best is None or spread > best[1]):
            best = (cand, spread)
    assert best and best[1] >= 4, "fixture no longer varied"
    return best[0]


@pytest.mark.parametrize("slots,sync", [(1, 1), (4, 1), (5, 8), (64, 8)])
def test_same_answers_as_one_at_a_time(slots, sync):
    pm, _, names = tiny(shared=False)
    pm.set_adapter(names[0])
    tok, cap = Tok(), 40
    pm.generation_config.eos_token_id = varied_eos(pm, tok, cap)
    want = [bt.batched_generate(pm, tok, [p], cap)[0] for p in PROMPTS]
    st = {}
    got = continuous_generate(pm, tok, PROMPTS, cap, slots=slots, sync_every=sync, stats=st)
    assert got == want
    assert any(w["finished"] for w in want) and any(not w["finished"] for w in want)
    if slots == 5:
        assert st["prefills"] > 2                     # rows really were replaced


def test_same_answers_under_the_dense_hook():
    pm, view, names = tiny(shared=False)
    up, _ = dense_updates(view, names, "sum", dtype=torch.float32)
    tok = Tok()
    with applied(view, up):
        pm.generation_config.eos_token_id = varied_eos(pm, tok, 30)
        want = [bt.batched_generate(pm, tok, [p], 30)[0] for p in PROMPTS]
        assert continuous_generate(pm, tok, PROMPTS, 30, slots=6) == want


def test_fewer_steps_than_static_batches():
    pm, _, names = tiny(shared=False)
    pm.set_adapter(names[0])
    tok, cap = Tok(), 40
    pm.generation_config.eos_token_id = varied_eos(pm, tok, cap)
    st = {}
    got = continuous_generate(pm, tok, PROMPTS, cap, slots=4, sync_every=4, stats=st)
    static = sum(max(g["n_new"] for g in got[i:i + 4]) for i in range(0, len(got), 4))
    assert st["decode_steps"] < static


def test_scorer_survives_endless_digits():
    text = "The answer is " + "9" * 900
    assert gsm8k_extract_answer(text) is not None
    assert gsm8k_score(text, "#### 18") == 0
    assert gsm8k_score("#### 1" + "0" * 400, "#### 1" + "0" * 400) in (0, 1)
    assert gsm8k_score("so #### 18.0", "#### 18") == 1
