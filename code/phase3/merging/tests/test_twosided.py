"""Tests for notes/prereg_twosided_2026-12-02.md: PEFT factor-wise merges, dense
updates, batched evaluation and scale selection. CPU, tiny random models."""
from __future__ import annotations

import pytest
import torch

transformers = pytest.importorskip("transformers")
peft = pytest.importorskip("peft")

from eval import batched as bt
from eval import twosided_select as ts
from merging.dense import applied, dense_updates
from merging.factorwise import (RULES, factorwise_linear, lorahub, mean_equivalent_weight,
                                merge_peft_factorwise)
from merging.peft_model_view import PeftModelView

T, R = 4, 4


def tiny(shared: bool, identical: bool = False):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=48,
                                   num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, max_position_embeddings=256,
                                   pad_token_id=0, bos_token_id=1, eos_token_id=2)
    m = transformers.LlamaForCausalLM(cfg).eval()
    lc = lambda: LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.0,
                            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    names = [f"t{i}" for i in range(T)]
    pm = get_peft_model(m, lc(), adapter_name=names[0])
    for n in names[1:]:
        pm.add_adapter(n, lc())
    g = torch.Generator().manual_seed(1)
    for mod in PeftModelView(pm)._layers.values():
        A0 = torch.randn(mod.lora_A[names[0]].weight.shape, generator=g)
        B0 = torch.randn(mod.lora_B[names[0]].weight.shape, generator=g) * 0.05
        for n in names:
            A = A0 if shared else torch.randn(A0.shape, generator=g)
            B = B0 if identical else torch.randn(B0.shape, generator=g) * 0.05
            mod.lora_A[n].weight.data.copy_(A)
            mod.lora_B[n].weight.data.copy_(B)
    return pm.eval(), PeftModelView(pm), names


def delta(view, name, layer):
    return view.get_delta(name, layer)


def mean_delta(view, names, layer):
    return sum(delta(view, n, layer) for n in names) / len(names)


def test_peft_linear_is_our_closed_form():
    pm, view, names = tiny(shared=False)
    w = merge_peft_factorwise(view, names, "m", "linear")
    for layer in view.layer_names():
        f = [view.get_layer(n, layer) for n in names]
        A, B = factorwise_linear([x.A for x in f], [x.B for x in f], [x.scaling for x in f], [w] * T)
        assert torch.allclose(delta(view, "m", layer), B @ A, atol=1e-5)


def test_lorahub_is_peft_linear_with_squared_weight():
    pm, view, names = tiny(shared=False)
    layer = view.layer_names()[0]
    f = [view.get_layer(n, layer) for n in names]
    c = 0.37
    A1, B1 = lorahub([x.A for x in f], [x.B for x in f], f[0].scaling, [c] * T)
    A2, B2 = factorwise_linear([x.A for x in f], [x.B for x in f], [x.scaling for x in f], [c * c] * T)
    assert torch.allclose(B1 @ A1, B2 @ A2, atol=1e-5)


def test_shared_A_linear_is_the_mean_and_independent_is_not():
    for shared in (True, False):
        pm, view, names = tiny(shared=shared)
        merge_peft_factorwise(view, names, "m", "linear")
        rel = [float((delta(view, "m", l) - mean_delta(view, names, l)).norm()
                     / mean_delta(view, names, l).norm()) for l in view.layer_names()]
        assert (max(rel) < 1e-4) if shared else (min(rel) > 0.3), (shared, rel)


@pytest.mark.parametrize("rule", RULES)
def test_mean_equivalent_weight_on_identical_adapters(rule):
    """With density 1 and identical adapters every rule must return the adapter."""
    pm, view, names = tiny(shared=True, identical=True)
    merge_peft_factorwise(view, names, "m", rule, density=None if rule == "linear" else 1.0)
    for l in view.layer_names():
        assert torch.allclose(delta(view, "m", l), delta(view, names[0], l), atol=1e-4)
    assert mean_equivalent_weight(rule, T) == (1.0 if rule in ("ties", "dare_ties") else 1 / 16)


def test_scaling_the_merge_equals_scaling_the_peft_weight():
    pm, view, names = tiny(shared=False)
    merge_peft_factorwise(view, names, "m", "linear")
    pm.base_model.add_weighted_adapter(names, [1 / T] * T, "m4", combination_type="linear")
    for l in view.layer_names():
        assert torch.allclose(4 * delta(view, "m", l), delta(view, "m4", l), atol=1e-5)


def test_dense_mean_hook_matches_cat_adapter():
    pm, view, names = tiny(shared=False)
    up, diag = dense_updates(view, names, "mean", dtype=torch.float32)
    ids = torch.randint(3, 64, (2, 17))
    with torch.no_grad(), applied(view, up):
        got = pm(input_ids=ids).logits
    pm.base_model.add_weighted_adapter(names, [1 / T] * T, "cat", combination_type="cat")
    pm.set_adapter("cat")
    with torch.no_grad():
        want = pm(input_ids=ids).logits
        assert torch.allclose(got, want, atol=1e-5)
        with pm.disable_adapter():                    # hooks are gone again
            assert not torch.allclose(pm(input_ids=ids).logits, want, atol=1e-4)
    assert any("amp" in d for d in diag.values())


def test_dense_wudi_closed_leaves_the_truncated_version_behind():
    from merging.registry import REGISTRY
    pm, view, names = tiny(shared=False)
    up, _ = dense_updates(view, names, "wudi_closed", dtype=torch.float32)
    REGISTRY["wudi"](view, names, [1 / T] * T, "m", mode="closed", omega=1e-6)
    l = view.layer_names()[0]
    U, S, Vh = torch.linalg.svd(up[l], full_matrices=False)
    assert torch.allclose(delta(view, "m", l), (U[:, :R] * S[:R]) @ Vh[:R], atol=1e-3)
    assert int((S > 1e-4 * S[0]).sum()) > R


class Tok:
    """Characters as tokens, with a chat template; enough for both evaluators."""
    pad_token_id, eos_token_id = 0, 2

    def apply_chat_template(self, msgs, tokenize, add_generation_prompt):
        s = "".join(f"<{m['role'][0]}>{m['content']}~" for m in msgs)
        return s + ("<a>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, truncation=False, max_length=None):
        ids = [2 if ch == "~" else 3 + ord(ch) % 61 for ch in text]
        return type("E", (), {"input_ids": ids[:max_length] if truncation else ids})()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(map(str, ids))


def test_batched_nll_matches_one_at_a_time():
    pm, _, names = tiny(shared=False)
    pm.set_adapter(names[0])
    tok, g = Tok(), torch.Generator().manual_seed(3)
    data = [{"prompt": "q" * int(torch.randint(1, 30, (1,), generator=g)) + str(i),
             "answer": "a" * int(torch.randint(1, 40, (1,), generator=g)) + str(i * 7)} for i in range(13)]
    data.append({"prompt": "x" * 90, "answer": "gone"})      # truncated away at 64
    got = bt.batched_nll(pm, tok, data, max_len=64, token_budget=200)
    assert got[-1]["n"] == 0
    for ex, o in zip(data[:-1], got):
        f, p = bt._encode_pair(tok, ex, 64)
        ids = torch.tensor([f])
        lab = ids.clone()
        lab[:, :p] = -100
        with torch.no_grad():
            loss = pm(input_ids=ids, labels=lab).loss
        assert o["n"] == len(f) - p
        assert abs(o["nll_sum"] / o["n"] - float(loss)) < 1e-4


def test_batched_generation_matches_one_at_a_time_and_flags_the_end():
    pm, _, names = tiny(shared=False)
    pm.set_adapter(names[0])
    pm.generation_config.eos_token_id = 2
    tok = Tok()
    prompts = ["abc" * k + str(k) for k in range(1, 8)]
    one = [bt.batched_generate(pm, tok, [p], 24)[0] for p in prompts]
    many = bt.batched_generate(pm, tok, prompts, 24, batch_size=3)
    assert [o["text"] for o in one] == [m["text"] for m in many]
    # whatever token a run emits third, declared as EOS, must end it after two
    third = int(one[0]["text"].split()[2])
    first = one[0]["text"].split().index(str(third))
    pm.generation_config.eos_token_id = third
    r = bt.batched_generate(pm, tok, prompts, 24, batch_size=3)[0]
    assert r["finished"] and r["n_new"] == first
    assert all(m["n_new"] == 24 for m in many if not m["finished"])


def test_scale_selection_uses_only_the_selection_half_and_skips_overlap():
    n = 1000
    ov = {"t": [False] * n}
    own = {"t": [{"nll_sum": 1.0, "n": 1}] * n}
    mk = lambda test, sel: {"t": [{"nll_sum": test, "n": 1}] * 500 + [{"nll_sum": sel, "n": 1}] * 500}
    by = {1: mk(1.0, 3.0), 2: mk(9.0, 1.5), 4: mk(1.0, 1.5)}
    c, w = ts.select_scale(by, own, ov)
    assert c == 2 and w == {1: 2.0, 2: 0.5, 4: 0.5}
    bad = [dict(x) for x in by[1]["t"]]
    bad[0] = {"nll_sum": 1e6, "n": 1}
    ov2 = {"t": [True] + [False] * 999}
    assert ts.worst(ts.excess({"t": bad}, own, ov2, ts.TEST)) == 0.0
    assert ts.worst({"a": float("nan"), "b": 0.1}) == float("inf")
