"""Prefill -> compress once -> greedy decode (Step 5). Owner: Member A.

    from kvcomp import load_model, make_config, generate
    model, tok = load_model("Qwen/Qwen2.5-1.5B-Instruct")
    ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                  add_generation_prompt=True, return_tensors="pt")
    text, stats = generate(model, tok, ids, make_config("a_plus_b", budget_per_head=512))

Notes
  * The first answer token comes from the prefill logits (full attention), as in
    SnapKV; compression affects every later token.
  * Evicted tokens are hidden with masks and INT8/INT4 tokens are replaced by
    their quantize-dequantize values, so accuracy matches real compression while
    memory is reported from the byte model (stats["byte_ratio"]).
"""
import inspect
import time

import torch

from .attention import ATTN_NAME, STATE, register
from .planner import build_plan
from .quant import fake_quant


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name, device=None, dtype=None):
    """Load a causal LM that uses the kvcomp attention function."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    register()
    device = device or pick_device()
    dtype = dtype or (torch.float32 if device == "cpu" else torch.float16)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation=ATTN_NAME)
    return model.to(device).eval(), tok


def layer_kv(cache, i):
    """(keys, values) tensors of layer i, [B, H_kv, S, d], across transformers cache versions."""
    if hasattr(cache, "layers"):                 # transformers >= 4.56
        return cache.layers[i].keys, cache.layers[i].values
    if hasattr(cache, "key_cache"):              # 4.53 - 4.55
        return cache.key_cache[i], cache.value_cache[i]
    return cache[i][0], cache[i][1]              # legacy tuple


@torch.no_grad()
def apply_plan(cache, precision, cfg):
    """Fake-quantize INT8 / INT4 tokens in the cache, in place."""
    for l, prec in enumerate(precision):
        k, v = layer_kv(cache, l)
        for h in range(prec.shape[0]):
            for bits in (8, 4):
                idx = (prec[h] == bits).nonzero().squeeze(-1)     # ascending positions
                if idx.numel() == 0:
                    continue
                k[0, h, idx] = fake_quant(k[0, h, idx], bits, cfg.group_size, cfg.key_quant_axis)
                v[0, h, idx] = fake_quant(v[0, h, idx], bits, cfg.group_size, cfg.value_quant_axis)


def _logits_kwargs(model):
    params = inspect.signature(model.forward).parameters
    if "logits_to_keep" in params:
        return {"logits_to_keep": 1}
    if "num_logits_to_keep" in params:
        return {"num_logits_to_keep": 1}
    return {}


def _eos_ids(model, tok):
    ids = set()
    for src in (model.generation_config.eos_token_id, tok.eos_token_id):
        if src is None:
            continue
        ids.update(src if isinstance(src, (list, tuple)) else [src])
    return ids


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _prefill_storage_bytes(cache, layers):
    sizes = {}
    for layer in range(layers):
        for tensor in layer_kv(cache, layer):
            storage = tensor.untyped_storage()
            sizes[(tensor.device, storage.data_ptr())] = storage.nbytes()
    return sum(sizes.values())


@torch.no_grad()
def generate(model, tok, input_ids, cfg, max_new_tokens=32, *,
             observation_span=None, measure_kv_storage=False):
    """Greedy generation for one prompt. An optional [start, end) span selects scoring Queries."""
    if input_ids.shape[0] != 1:
        raise ValueError("batch size must be 1")
    device = model.device
    input_ids = input_ids.to(device)
    n = input_ids.shape[1]
    if observation_span is not None:
        start, end = observation_span
        if not cfg.enabled or not 0 <= start < end <= n:
            raise ValueError("Observation span must fit inside a compressed prompt")

    stats = {"method": cfg.method, "n_input_tokens": n}
    eos = _eos_ids(model, tok)

    try:
        STATE.reset()
        STATE.window = cfg.window
        STATE.observation_span = observation_span
        STATE.mode = "capture" if cfg.enabled else "off"

        _sync(device)
        t0 = time.perf_counter()
        out = model(input_ids=input_ids, use_cache=True, **_logits_kwargs(model))
        cache = out.past_key_values

        if cfg.enabled:
            n_layers = model.config.num_hidden_layers
            if len(STATE.raw_scores) != n_layers:
                raise RuntimeError(
                    f"kvcomp attention ran in {len(STATE.raw_scores)} of {n_layers} layers; "
                    f"model.config._attn_implementation = {model.config._attn_implementation!r}. "
                    "Load the model with load_model() or attn_implementation='kvcomp'.")
            raw = [STATE.raw_scores[i] for i in range(n_layers)]
            STATE.raw_scores = {}
            head_dim = layer_kv(cache, 0)[0].shape[-1] if cfg.exact_budget else None
            precision, plan_stats = build_plan(raw, cfg, head_dim=head_dim)
            apply_plan(cache, precision, cfg)
            STATE.keep = {i: p > 0 for i, p in enumerate(precision)}
            STATE.mode = "masked"
            stats.update(plan_stats)
        else:
            STATE.mode = "off"
        if measure_kv_storage:
            stats["prefill_kv_storage_bytes"] = _prefill_storage_bytes(
                cache, model.config.num_hidden_layers)
        _sync(device)
        stats["ttft_s"] = time.perf_counter() - t0      # prefill + compression

        next_tok = out.logits[:, -1].argmax(dim=-1, keepdim=True)
        generated = [next_tok]
        t1 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            if next_tok.item() in eos:
                break
            out = model(input_ids=next_tok, past_key_values=cache, use_cache=True)
            next_tok = out.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
        _sync(device)
        stats["decode_s"] = time.perf_counter() - t1
        stats["n_new_tokens"] = len(generated)
    finally:
        STATE.reset()

    text = tok.decode(torch.cat(generated, dim=1)[0], skip_special_tokens=True)
    return text.strip(), stats