"""Validate native FP8 Llama against the fixed tuning prompts, without tuning."""
import argparse
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

import torch
from transformers import AutoConfig, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.data import load_examples, load_split
from eval.prompt import ANSWER_INSTRUCTION, MAX_NEW_TOKENS, build_input_ids, instruction_span
from kvcomp import make_config
from kvcomp.bytes import pair_bytes
from kvcomp.fp8 import load_llama_fp8
from kvcomp.member_b_attention import register_chunked
from kvcomp import runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    config = AutoConfig.from_pretrained(args.model, revision=args.revision)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = load_llama_fp8(args.model, args.revision, config, register_chunked(128), "cuda")
    layers, heads, dim = config.num_hidden_layers, config.num_key_value_heads, config.head_dim
    bytes_per_token = layers * heads * pair_bytes(dim)
    examples = load_split(ROOT / "data/splits.json",
                          load_examples(ROOT / "data/passage_retrieval_en.jsonl"), "tune")[:2]
    recorded = []

    def finite(x):
        torch._assert_async(torch.isfinite(x).all(), "Nonfinite score or KV entry")

    def check_forward(module, inputs, output):
        finite(output.logits)
        cache = output.past_key_values
        first_key, _ = runner.layer_kv(cache, 0)
        if first_key.shape[-2] == length:
            for i in range(layers):
                for tensor in runner.layer_kv(cache, i):
                    assert tensor.dtype == torch.float16 and tensor.shape == (1, heads, length, dim)
                    finite(tensor)

    logits_check = model.register_forward_hook(check_forward)
    plan_impl, apply_impl = runner.build_plan, runner.apply_plan

    def checked_plan(raw, cfg, **kwargs):
        assert len(raw) == layers and all(t.shape == (heads, length) for t in raw)
        for t in raw:
            finite(t)
        plan, stats = plan_impl(raw, cfg, **kwargs)
        assert len(stats["head_budget_units"]) == layers
        assert all(len(x) == heads for x in stats["head_budget_units"])
        assert not stats["over_budget"]
        for t in plan:
            assert bool((t[:, :4] == 16).all() and (t[:, -64:] == 16).all())
            if cfg.budget_per_head >= length:
                assert bool((t == 16).all())
        return plan, stats

    def checked_apply(cache, plan, cfg):
        protected = []
        for i in range(layers):
            for t in runner.layer_kv(cache, i):
                assert t.dtype == torch.float16 and t.shape == (1, heads, length, dim)
                protected.append((t, t[..., :4, :].clone(), t[..., -64:, :].clone()))
        apply_impl(cache, plan, cfg)
        for t, prefix, suffix in protected:
            assert torch.equal(t[..., :4, :], prefix) and torch.equal(t[..., -64:, :], suffix)
            finite(t)

    for example in examples:
        ids = build_input_ids(tok, example)
        length = ids.shape[-1]
        span = instruction_span(tok, example, ids)
        assert tok.decode(ids[0, span[0]:span[1]], clean_up_tokenization_spaces=False).strip() == ANSWER_INSTRUCTION
        full, stats = runner.generate(model, tok, ids, make_config("full"),
                                      max_new_tokens=MAX_NEW_TOKENS, measure_kv_storage=True)
        assert re.fullmatch(r"Paragraph\s+(?:[1-9]|[12][0-9]|30)", full, re.IGNORECASE), full
        storage_bytes = stats["prefill_kv_storage_bytes"]
        assert storage_bytes >= length * bytes_per_token
        records = []
        for method in ("snapkv", "a_only", "b_only", "a_plus_b"):
            extras = {"alpha": 0.25} if method in ("a_only", "a_plus_b") else {}
            for budget in (256, 512, 1024, length):
                if example is not examples[0] and budget != 512:
                    continue
                cfg = make_config(method, budget_per_head=budget, window=64, exact_budget=True, **extras)
                with patch.object(runner, "build_plan", checked_plan), patch.object(runner, "apply_plan", checked_apply):
                    pred, stats = runner.generate(model, tok, ids, cfg, max_new_tokens=MAX_NEW_TOKENS,
                                                  observation_span=span)
                assert stats["used_units"] <= stats["budget_units"]
                if budget == length:
                    assert pred == full and stats["byte_ratio"] == 1.0, (method, pred, full)
                records.append(dict(method=method, budget=budget, pred=pred,
                                    estimated_kv_bytes=round(stats["used_units"] * pair_bytes(dim))))
                print(example["_id"][:8], method, budget, pred, flush=True)
        recorded.append(dict(id=example["_id"], tokens=length, instruction_span=span,
                             full_pred=full, full_kv_bytes=length * bytes_per_token,
                             full_kv_storage_bytes=storage_bytes, runs=records))
    logits_check.remove()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(layers=layers, kv_heads=heads, head_dim=dim,
                                        budget_bytes={b: b * bytes_per_token for b in (256, 512, 1024)},
                                        cases=recorded), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
