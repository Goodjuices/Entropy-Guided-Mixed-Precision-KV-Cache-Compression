"""Tests that need torch + transformers. Uses a tiny RANDOM Qwen2 model: no download needed."""
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from kvcomp import make_config  # noqa: E402
from kvcomp.attention import ATTN_NAME, register  # noqa: E402
from kvcomp.planner import build_plan  # noqa: E402
from kvcomp.quant import fake_quant  # noqa: E402
from kvcomp.runner import generate  # noqa: E402
from kvcomp.scoring import pool_scores, window_scores  # noqa: E402

N_PROMPT = 300


class _Tok:
    """Minimal tokenizer stand-in for generate()."""
    eos_token_id = None

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


@pytest.fixture(scope="module")
def models():
    import copy

    from transformers import AutoModelForCausalLM, Qwen2Config
    register()
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=512, hidden_size=192, intermediate_size=384, num_hidden_layers=2,
                      num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=2048,
                      tie_word_embeddings=True)   # head_dim = 32
    # separate config copies: otherwise building `ref` can switch `ours` back to sdpa
    ours = AutoModelForCausalLM.from_config(copy.deepcopy(cfg), attn_implementation=ATTN_NAME,
                                            torch_dtype=torch.float32).eval()
    ref = AutoModelForCausalLM.from_config(copy.deepcopy(cfg), attn_implementation="sdpa",
                                           torch_dtype=torch.float32).eval()
    ref.load_state_dict(ours.state_dict())
    ours.generation_config.eos_token_id = None
    return ours, ref


@pytest.fixture(scope="module")
def prompt():
    return torch.randint(0, 512, (1, N_PROMPT), generator=torch.Generator().manual_seed(1))


# ---------- attention function ----------
def test_matches_sdpa(models, prompt):
    ours, ref = models
    assert ours.config._attn_implementation == ATTN_NAME
    assert ref.config._attn_implementation == "sdpa"
    with torch.no_grad():
        a = ours(prompt).logits
        b = ref(prompt).logits
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()


# ---------- scoring ----------
def test_window_scores_brute_force():
    torch.manual_seed(0)
    h_kv, n_rep, n, w, d = 2, 3, 50, 8, 16
    q = torch.randn(1, h_kv * n_rep, w, d)
    k = torch.randn(1, h_kv, n, d)
    got = window_scores(q, k, n_rep, d ** -0.5)
    want = torch.zeros(h_kv, n)
    for hq in range(h_kv * n_rep):
        for i in range(w):
            pos = n - w + i
            logits = (k[0, hq // n_rep, : pos + 1] @ q[0, hq, i]) * d ** -0.5
            want[hq // n_rep, : pos + 1] += torch.softmax(logits, -1) / n_rep
    assert torch.allclose(got, want, atol=1e-5)


def test_pool_keeps_shape_and_peaks():
    s = torch.zeros(2, 20)
    s[0, 10] = 1.0
    p = pool_scores(s, 7)
    assert p.shape == s.shape
    assert (p[0, 7:14] == 1).all() and p[0, 6] == 0 and p[0, 14] == 0


# ---------- quantization ----------
@pytest.mark.parametrize("axis", ["token", "channel"])
def test_fake_quant_error_drops_with_bits(axis):
    torch.manual_seed(0)
    x = torch.randn(70, 64)
    e8 = (fake_quant(x, 8, 32, axis) - x).abs().mean()
    e4 = (fake_quant(x, 4, 32, axis) - x).abs().mean()
    assert e8 < e4 < 0.5
    assert fake_quant(x, 4, 32, axis).shape == x.shape
    assert torch.equal(fake_quant(x, 16), x)


# ---------- planner ----------
def test_plan_respects_budget_and_protection():
    torch.manual_seed(0)
    raw = [torch.rand(2, 1000) for _ in range(3)]
    for method in ["snapkv", "a_only", "b_only", "a_plus_b"]:
        cfg = make_config(method, budget_per_head=128, window=16)
        prec, st = build_plan(raw, cfg)
        assert st["used_units"] <= st["budget_units"] + 1e-6
        for p in prec:
            assert (p[:, :4] == 16).all() and (p[:, -16:] == 16).all()
    # SnapKV: every head keeps exactly budget - protected candidates
    prec, _ = build_plan(raw, make_config("snapkv", budget_per_head=128, window=16))
    for p in prec:
        assert ((p > 0).sum(dim=1) == 128).all()


# ---------- end-to-end ----------
def test_unlimited_budget_equals_full(models, prompt):
    ours, _ = models
    full_text, _ = generate(ours, _Tok(), prompt, make_config("full"), max_new_tokens=12)
    for method in ["snapkv", "a_plus_b"]:
        text, st = generate(ours, _Tok(), prompt, make_config(method, budget_per_head=10_000), max_new_tokens=12)
        assert text == full_text, method
        assert st["byte_ratio"] == pytest.approx(1.0)


def test_compressed_runs(models, prompt):
    ours, _ = models
    for method in ["snapkv", "a_only", "b_only", "a_plus_b"]:
        text, st = generate(ours, _Tok(), prompt, make_config(method, budget_per_head=64, window=16),
                            max_new_tokens=8)
        assert st["n_new_tokens"] == 8 and st["byte_ratio"] < 0.3

@pytest.mark.parametrize("axis", ["token", "channel"])
@pytest.mark.parametrize("n", [1, 33, 65])
def test_fake_quant_constant_and_odd_sizes(axis, n):
    # n = 32k + 1 leaves a last channel group with one real row (all values equal)
    torch.manual_seed(0)
    x = torch.randn(n, 64).half()
    for bits in (8, 4):
        y = fake_quant(x, bits, 32, axis)
        assert torch.isfinite(y).all()
    const = torch.full((n, 64), 0.37).half()
    assert torch.equal(fake_quant(const, 4, 32, axis), const)

def test_pooling_does_not_leak_from_protected_tokens():
    # candidates all score 0 except one in the middle; protected tokens score 1
    n, window, sinks = 100, 16, 4
    raw = torch.zeros(1, n)
    raw[0, :sinks] = 1.0
    raw[0, -window:] = 1.0
    raw[0, 50] = 0.5
    cfg = make_config("snapkv", budget_per_head=sinks + window + 7, window=window)
    [prec], _ = build_plan([raw], cfg)
    kept = (prec[0, sinks:n - window] > 0).nonzero().squeeze(-1) + sinks
    # the 7 kept candidates are the pooled neighbourhood of position 50, not the boundary tokens
    assert kept.tolist() == list(range(47, 54))