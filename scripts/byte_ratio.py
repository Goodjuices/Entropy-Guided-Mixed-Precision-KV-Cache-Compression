"""Task 3 (Member D): byte accounting of every method on real prompts.

For each example, method and budget: runs runner.generate once and reports the planner's used_units,
budget_units and byte_ratio, the tokens per tier, the exact cost from bytes.exact_tier_units (which also
counts partly filled per-channel Key groups) and the answer. Fails if used_units > budget_units.

Usage (Colab GPU):
    python scripts/byte_ratio.py --data data/passage_retrieval_en.jsonl --examples 0 1 2
    python scripts/byte_ratio.py --tiny          # random tiny model, no download: checks that the script runs
"""
import argparse
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch

import kvcomp.runner as runner
from kvcomp.bytes import exact_tier_units
from kvcomp.config import PRESETS, make_config

ENABLED = [m for m in PRESETS if PRESETS[m].get("enabled")]


class _Capture:
    """Wraps runner.build_plan to keep the last precision map (generate() does not return it)."""

    def __init__(self):
        self.precision = None
        self._orig = runner.build_plan

    def __call__(self, raw, cfg):
        precision, stats = self._orig(raw, cfg)
        self.precision = [p.cpu() for p in precision]
        return precision, stats


def exact_units(precision, head_dim, group_size):
    total = 0.0
    for prec in precision:
        for h in range(prec.shape[0]):
            for bits in (16, 8, 4):
                total += exact_tier_units(int((prec[h] == bits).sum()), bits, head_dim, group_size)
    return total


class _TinyTok:
    eos_token_id = None

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(i)) for i in ids)


def tiny_setup():
    import copy
    from transformers import AutoModelForCausalLM, Qwen2Config
    from kvcomp.attention import ATTN_NAME, register
    register()
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=512, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                      tie_word_embeddings=True)                      # head_dim = 64
    model = AutoModelForCausalLM.from_config(copy.deepcopy(cfg), attn_implementation=ATTN_NAME,
                                             torch_dtype=torch.float32).eval()
    model.generation_config.eos_token_id = None
    ids = torch.randint(0, 512, (1, 1500), generator=torch.Generator().manual_seed(1))
    return model, _TinyTok(), [("tiny", ids, None)]


def real_setup(a):
    from run_full_cache import build_input_ids, load_examples, retrieval_score  # scripts/ is on sys.path
    model, tok = runner.load_model(a.model)
    rows = load_examples(a.data)
    items = []
    for i in a.examples:
        ids = build_input_ids(tok, rows[i])
        ids = ids if torch.is_tensor(ids) else ids["input_ids"]
        items.append((rows[i]["_id"], ids, (rows[i]["answers"], retrieval_score)))
    return model, tok, items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", help="LongBench jsonl, e.g. data/passage_retrieval_en.jsonl")
    ap.add_argument("--examples", type=int, nargs="+", default=[0], help="row indices in --data")
    ap.add_argument("--methods", nargs="+", default=ENABLED, choices=ENABLED)
    ap.add_argument("--budgets", type=int, nargs="+", default=[512, 1024])
    ap.add_argument("--max-new-tokens", type=int, default=16)
    ap.add_argument("--tiny", action="store_true", help="random tiny model, no download")
    a = ap.parse_args()
    if not a.tiny and not a.data:
        ap.error("give --data or --tiny")

    model, tok, items = tiny_setup() if a.tiny else real_setup(a)
    mc = model.config
    head_dim = getattr(mc, "head_dim", None) or mc.hidden_size // mc.num_attention_heads
    cap = _Capture()
    runner.build_plan = cap

    print("| example | N | method | budget | used / budget | byte_ratio | exact byte_ratio | FP16 / INT8 / INT4 tokens | answer | score |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    failures = []
    for ex_id, ids, ref in items:
        n = ids.shape[1]
        if ref:
            text, _ = runner.generate(model, tok, ids, make_config("full"), a.max_new_tokens)
            score = ref[1](text, ref[0][0])
            print(f"| {ex_id} | {n} | full | - | - | 1.0000 | 1.0000 | - | {text.strip()[:30]!r} | {score:.2f} |")
        for method in a.methods:
            for budget in a.budgets:
                cfg = make_config(method, budget_per_head=budget)
                text, s = runner.generate(model, tok, ids, cfg, a.max_new_tokens)
                exact = exact_units(cap.precision, head_dim, cfg.group_size)
                t = s["tier_tokens"]
                score = f"{ref[1](text, ref[0][0]):.2f}" if ref else "-"
                print(f"| {ex_id} | {n} | {method} | {budget} | {s['used_units']:.0f} / {s['budget_units']} "
                      f"| {s['byte_ratio']:.4f} | {exact / s['full_units']:.4f} "
                      f"| {t['fp16']} / {t['int8']} / {t['int4']} | {text.strip()[:30]!r} | {score} |")
                if s["used_units"] > s["budget_units"] + 1e-6:
                    failures.append((ex_id, method, budget, s["used_units"], s["budget_units"]))
    if failures:
        raise SystemExit(f"used_units > budget_units in {failures}")
    print("\nall runs: used_units <= budget_units")


if __name__ == "__main__":
    main()
