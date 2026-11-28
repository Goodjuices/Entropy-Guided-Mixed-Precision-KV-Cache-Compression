"""Member B's baseline contract tests. All use small random tensors/models offline."""
import copy
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, Qwen2Config

from kvcomp import make_config
from kvcomp.attention import ATTN_NAME, STATE, kvcomp_attention, register
from kvcomp.planner import build_plan
from kvcomp.runner import generate
from kvcomp.scoring import window_scores


@pytest.fixture(autouse=True)
def clean_state():
    STATE.reset()
    yield
    STATE.reset()


@pytest.mark.parametrize('seed', range(5))
def test_reference_attention_and_selection(seed):
    """Independent NVIDIA kvpress window-attention formula, FP32; no full N*N matrix.

    https://github.com/NVIDIA/kvpress/blob/main/kvpress/presses/snapkv_press.py
    Pooling disabled (kernel=1) isolates score and head-group alignment from the
    intentional max/avg-pooling and sink differences in docs/snapkv_check.md.
    """
    g = torch.Generator().manual_seed(seed)
    n, w, d, groups, heads, budget = 151, 32, 16, 6, 2, 64
    q = torch.randn(1, heads * groups, w, d, generator=g)
    k = torch.randn(1, heads, n, d, generator=g)
    raw = window_scores(q, k, groups, d ** -0.5)
    logits = q @ k.repeat_interleave(groups, dim=1).transpose(-1, -2) / d ** 0.5
    mask = torch.triu(torch.full_like(logits, float('-inf')), diagonal=n-w+1)
    probs = (logits + mask).softmax(-1)
    reference = probs[..., :-w].mean(-2).reshape(1, heads, groups, n-w).mean(2)[0]
    torch.testing.assert_close(raw[:, :-w] / w, reference, atol=1e-7, rtol=1e-5)
    precision, _ = build_plan([raw], make_config('snapkv', window=w, n_sink=0,
                                                pool_kernel=1, budget_per_head=budget))
    selected = reference.topk(budget-w, dim=-1).indices
    expected = torch.zeros(heads, n, dtype=torch.bool)
    expected.scatter_(1, selected, True)
    expected[:, -w:] = True
    assert torch.equal(precision[0] > 0, expected)


def test_observation_window_does_not_leak_into_candidates():
    """Planner pools only inside the candidate range, like reference SnapKV (fixed by A)."""
    raw = torch.zeros(1, 20)
    raw[0, 5] = 2
    raw[0, 16] = 100  # protected observation token; not a historical candidate
    prec, _ = build_plan([raw], make_config('snapkv', window=4, n_sink=0,
                                           pool_kernel=7, budget_per_head=5))
    history_pool = F.max_pool1d(raw[:, None, :16], 7, stride=1, padding=3)[:, 0]
    selected = (prec[0][0, :16] > 0).nonzero().flatten()
    assert selected.numel() == 1
    # The window peak no longer raises positions 13..15; the pick comes from
    # the pooled neighbourhood of position 5, exactly as in reference SnapKV.
    best = (history_pool[0] == history_pool[0].max()).nonzero().flatten().tolist()
    assert selected.item() in best
    assert selected.item() not in (13, 14, 15)


@pytest.mark.parametrize('n', [1, 16, 32, 36, 128])
def test_protected_overlap_and_full_budget(n):
    raw = [torch.rand(2, n)]
    prec, stats = build_plan(raw, make_config('snapkv', budget_per_head=n, window=32))
    assert (prec[0] == 16).all()
    assert stats['used_units'] == 2*n
    assert not stats['over_budget']


def test_alpha_zero_fp16_is_identical_to_snapkv():
    raw = [torch.rand(2, 181, generator=torch.Generator().manual_seed(i)) for i in (0, 1)]
    a, sa = build_plan(raw, make_config('snapkv', budget_per_head=64))
    b, sb = build_plan(raw, make_config('a_plus_b', alpha=0, shares=(1, 0, 0), budget_per_head=64))
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    assert sa == sb


def test_mask_hides_evicted_values_and_keeps_new_tokens():
    # Uniform logits make the expected output an exact average of visible values.
    module = SimpleNamespace(layer_idx=0)
    q, k = torch.zeros(1, 4, 1, 1), torch.zeros(1, 2, 5, 1)
    v = torch.tensor([[[[1.], [10000.], [3.], [5.], [7.]],
                       [[10000.], [2.], [4.], [6.], [8.]]]])
    STATE.mode = 'masked'
    STATE.keep = {0: torch.tensor([[True, False, True], [False, True, True]])}
    for mask in (None, torch.ones(1, 1, 1, 5, dtype=torch.bool), torch.zeros(1, 1, 1, 5)):
        out, _ = kvcomp_attention(module, q, k, v, mask)
        torch.testing.assert_close(out.flatten(), torch.tensor([4., 4., 5., 5.]))


class Tokenizer:
    eos_token_id = None

    def decode(self, ids, **kwargs):
        return ' '.join(map(str, ids.tolist()))


@pytest.fixture
def tiny_model():
    register()
    torch.manual_seed(576)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64,
                        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                        max_position_embeddings=512, eos_token_id=None)
    model = AutoModelForCausalLM.from_config(config, attn_implementation=ATTN_NAME).eval()
    model.generation_config.eos_token_id = None
    return model


def test_multitoken_decode_matches_hf_and_unlimited(tiny_model):
    model = tiny_model
    config = copy.deepcopy(model.config)
    ref = AutoModelForCausalLM.from_config(config, attn_implementation='sdpa').eval()
    ref.load_state_dict(model.state_dict())
    ids = torch.randint(0, 64, (1, 50))
    with torch.no_grad():
        # Independent HF generation catches off-by-one cache/decode errors.
        want = ref.generate(ids, max_new_tokens=6, do_sample=False, eos_token_id=None,
                            pad_token_id=0, attention_mask=torch.ones_like(ids))[:, 50:]
    expected = Tokenizer().decode(want[0])
    for method in ('full', 'snapkv'):
        got, _ = generate(model, Tokenizer(), ids, make_config(method, budget_per_head=500), 6)
        assert got == expected
        assert STATE.mode == 'off' and not STATE.keep


def test_decode_retains_original_positions_and_last_logits(tiny_model):
    calls = []
    def record(module, args, kwargs):
        calls.append((kwargs.get('position_ids').clone(), kwargs.get('cache_position').clone()))
    # Qwen decoder layers receive the original absolute positions from the model.
    handle = tiny_model.model.layers[0].register_forward_pre_hook(record, with_kwargs=True)
    ids = torch.randint(0, 64, (1, 80))
    try:
        generate(tiny_model, Tokenizer(), ids, make_config('snapkv', budget_per_head=40), 4)
    finally:
        handle.remove()
    assert torch.equal(calls[0][0], torch.arange(80)[None])
    assert [x[0].item() for x in calls[1:]] == [80, 81, 82]
    assert [x[1].item() for x in calls[1:]] == [80, 81, 82]


def test_exception_cleans_global_state(tiny_model):
    def fail(*args, **kwargs):
        raise RuntimeError('injected prefill failure')
    hook = tiny_model.model.layers[0].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match='injected'):
            generate(tiny_model, Tokenizer(), torch.ones(1, 50, dtype=torch.long), make_config('snapkv'))
    finally:
        hook.remove()
    assert STATE.mode == 'off' and not STATE.raw_scores and not STATE.keep


@pytest.mark.parametrize('chunk', [1, 7, 64])
@pytest.mark.parametrize('mask_type', ['none', 'bool', 'float'])
def test_chunked_prefill_matches_causal_attention(chunk, mask_type):
    from kvcomp.member_b_attention import chunked_attention
    torch.manual_seed(11)
    q, k, v = torch.randn(1, 4, 31, 8), torch.randn(1, 2, 31, 8), torch.randn(1, 2, 31, 8)
    causal = torch.ones(31, 31, dtype=torch.bool).tril()[None, None]
    mask = None if mask_type == 'none' else causal
    if mask_type == 'float':
        mask = torch.zeros(1, 1, 31, 31).masked_fill(~causal, float('-inf'))
    module = SimpleNamespace(layer_idx=0)
    expected, _ = kvcomp_attention(module, q, k, v, mask)
    STATE.mode, STATE.window = 'capture', 8
    got, _ = chunked_attention(module, q, k, v, mask, chunk_size=chunk)
    torch.testing.assert_close(got, expected, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(STATE.raw_scores[0], window_scores(q[:, :, -8:], k, 2, 8**-.5))


def test_chunked_generation_matches_reference(tiny_model):
    from kvcomp.member_b_attention import register_chunked
    ids = torch.randint(0, 64, (1, 80))
    expected, _ = generate(tiny_model, Tokenizer(), ids, make_config('full'), 6)
    model = AutoModelForCausalLM.from_config(copy.deepcopy(tiny_model.config),
                    attn_implementation=register_chunked(13)).eval()
    model.load_state_dict(tiny_model.state_dict())
    model.generation_config.eos_token_id = None
    for method in ['full', 'snapkv']:
        got, _ = generate(model, Tokenizer(), ids, make_config(method, budget_per_head=500), 6)
        assert got == expected
    compressed, _ = generate(model, Tokenizer(), ids, make_config('snapkv', budget_per_head=40), 6)
    original, _ = generate(tiny_model, Tokenizer(), ids, make_config('snapkv', budget_per_head=40), 6)
    assert compressed == original



def test_observation_span_uses_original_causal_positions():
    torch.manual_seed(576)
    q = torch.randn(1, 2, 8, 4)
    k = torch.randn(1, 1, 8, 4)
    start, end = 2, 5
    logits = q[..., start:end, :] @ k.transpose(-1, -2) * 0.5
    future = torch.arange(8)[None, :] > torch.arange(start, end)[:, None]
    want = logits.masked_fill(future, -torch.inf).softmax(-1).sum(-2).mean(1)
    STATE.observation_span = (start, end)
    STATE.capture(0, q, k, 2, 0.5)
    torch.testing.assert_close(STATE.raw_scores[0], want)


def test_exact_planner_preserves_protection_and_budget():
    raw = [torch.rand(2, 1500)]
    cfg = make_config("b_only", window=64, budget_per_head=512, exact_budget=True)
    [precision], stats = build_plan(raw, cfg, head_dim=128)
    assert bool((precision[:, :4] == 16).all() and (precision[:, -64:] == 16).all())
    assert stats["tier_tokens"] == {"fp16": 580, "int8": 390, "int4": 704}
    assert stats["used_units"] == 1021.1875 and not stats["over_budget"]
