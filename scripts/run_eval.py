"""Evaluate one method on the fixed LongBench split with restartable JSONL output."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.data import load_examples, load_split
from eval.metrics import retrieval_score
from eval.prompt import MAX_NEW_TOKENS, build_input_ids, instruction_span
from kvcomp import PRESETS, make_config
from kvcomp.bytes import pair_bytes
from scripts.run_full_cache import fingerprint

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def checkpoint(path, text):
    """Replace a complete, small result file atomically under the run's writer lock."""
    temp = path.with_name(path.name + ".tmp")
    with temp.open("w", encoding="utf-8", newline="\n") as out:
        out.write(text)
        out.flush()
        os.fsync(out.fileno())
    temp.replace(path)


def evaluate(out, selected, metadata, predict):
    out.parent.mkdir(parents=True, exist_ok=True)
    run_id = fingerprint(metadata)
    expected = {row["_id"] for row in selected}
    meta_path = out.with_suffix(".meta.json")
    with FileLock(str(out) + ".lock", timeout=0):
        if meta_path.exists():
            if json.loads(meta_path.read_text(encoding="utf-8")) != metadata:
                raise ValueError("Output metadata differs; choose another --out")
        elif out.exists():
            raise ValueError("Existing output has no run metadata")
        else:
            checkpoint(meta_path, json.dumps(metadata, indent=2) + "\n")

        done = set()
        content = out.read_text(encoding="utf-8") if out.exists() else ""
        for line in content.splitlines():
            row = json.loads(line)
            if row["run_id"] != run_id or row["id"] not in expected or row["id"] in done:
                raise ValueError("Inconsistent or duplicate result in existing output")
            done.add(row["id"])
        for index, example in enumerate(selected, 1):
            eid = example["_id"]
            if eid in done:
                continue
            result = predict(example)
            score = max(retrieval_score(result["pred"], a) for a in example["answers"])
            result.update(id=eid, run_id=run_id, answer=example["answers"],
                          score=score, correct=score == 1.0)
            content = content.rstrip("\n") + ("\n" if content else "") + json.dumps(result) + "\n"
            checkpoint(out, content)
            print(f"{index}/{len(selected)} {eid}: score={score:g}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=PRESETS)
    parser.add_argument("--split", required=True, choices=("tune", "test"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data/passage_retrieval_en.jsonl")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits.json")
    parser.add_argument("--budget", type=int, default=512)
    parser.add_argument("--window", type=int, default=32,
                        help="Number of protected suffix tokens and default number of scoring Queries")
    parser.add_argument("--score-window", choices=("tail", "instruction"), default="tail",
                        help="Score with the final window or with the official answer instruction")
    parser.add_argument("--budget-accounting", choices=("exact", "averaged"), default="exact",
                        help="Include partial Key group metadata, or reproduce the original average-cost model")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", help="Default: audited commit for Qwen2.5-1.5B-Instruct")
    parser.add_argument("--prefill-chunk-size", type=int, default=128)
    parser.add_argument("--limit", type=int, help="Smoke test on the first N split IDs")
    args = parser.parse_args(argv)
    if min(args.window, args.budget) < 1 or args.prefill_chunk_size < 0:
        parser.error("Invalid budget, window or chunk size")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.score_window == "instruction" and args.method == "full":
        parser.error("Instruction scoring applies to compressed methods")
    if args.alpha is not None and args.method not in ("a_only", "a_plus_b"):
        parser.error("--alpha is only used by entropy-budget methods")
    if args.alpha is not None and not 0 <= args.alpha < float("inf"):
        parser.error("--alpha must be finite and nonnegative")

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from kvcomp.attention import ATTN_NAME, register
    from kvcomp.member_b_attention import register_chunked
    from kvcomp.runner import generate, pick_device

    selected = load_split(args.splits, load_examples(args.data), args.split)[:args.limit]
    overrides = dict(budget_per_head=args.budget, window=args.window,
                     exact_budget=args.budget_accounting == "exact")
    if args.alpha is not None:
        overrides["alpha"] = args.alpha
    cfg = make_config(args.method, **overrides)
    device = args.device or pick_device()
    rev = args.revision or (REVISION if args.model == MODEL else "main")
    config = AutoConfig.from_pretrained(args.model, revision=rev)
    revision = getattr(config, "_commit_hash", None) or rev
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    unit = pair_bytes(head_dim)
    n_heads = config.num_hidden_layers * config.num_key_value_heads
    files = [Path(__file__), *sorted((ROOT / "eval").glob("*.py")),
             *sorted((ROOT / "kvcomp").glob("*.py"))]
    metadata = {
        "model": args.model, "revision": revision, "dtype": "float16", "device": device,
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "split": args.split, "selected_ids": [row["_id"] for row in selected],
        "max_new_tokens": MAX_NEW_TOKENS, "prefill_chunk_size": args.prefill_chunk_size,
        "config": json.loads(json.dumps(cfg.to_dict())),
        "score_window": args.score_window, "budget_accounting": args.budget_accounting,
        "source_sha256": {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                          for f in files},
    }
    tok = model = None

    def predict(example):
        nonlocal tok, model
        if model is None:
            register()
            attention = register_chunked(args.prefill_chunk_size) if args.prefill_chunk_size else ATTN_NAME
            tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
            model = AutoModelForCausalLM.from_pretrained(
                args.model, revision=revision, torch_dtype=torch.float16,
                attn_implementation=attention,
            ).to(device).eval()
        ids = build_input_ids(tok, example)
        length = ids.shape[-1]
        if length + MAX_NEW_TOKENS > config.max_position_embeddings:
            raise ValueError(f"{example['_id']} exceeds model context; prompt length {length}")
        if cfg.enabled and min(length, cfg.n_sink + cfg.window) > cfg.budget_per_head:
            raise ValueError("Protected positions exceed the budget")
        span = instruction_span(tok, example, ids) if args.score_window == "instruction" else None
        pred, stats = generate(model, tok, ids, cfg, max_new_tokens=MAX_NEW_TOKENS,
                               observation_span=span, measure_kv_storage=True)
        if stats["n_input_tokens"] != length or stats.get("over_budget"):
            raise ValueError(f"Input length or KV budget mismatch for {example['_id']}")
        return {
            "method": cfg.method, "budget": cfg.budget_per_head if cfg.enabled else None,
            "alpha": cfg.alpha if cfg.enabled else None, "window": cfg.window if cfg.enabled else None,
            "pred": pred, "n_input_tokens": length, "ttft_s": stats["ttft_s"],
            "byte_ratio": stats["byte_ratio"] if cfg.enabled else 1.0,
            "kept_tokens_per_head": stats["kept_tokens_per_head"] if cfg.enabled else length,
            "score_window": args.score_window if cfg.enabled else None,
            "scoring_query_tokens": (span[1]-span[0] if span else min(length, cfg.window)) if cfg.enabled else None,
            "budget_accounting": args.budget_accounting if cfg.enabled else None,
            "estimated_prefill_kv_bytes": round(stats.get("used_units", n_heads * length) * unit),
            "prefill_kv_byte_limit": stats.get("budget_units") * unit if cfg.enabled else None,
            "prefill_kv_storage_bytes": stats["prefill_kv_storage_bytes"],
            "tier_tokens": stats.get("tier_tokens"),
        }

    evaluate(args.out, selected, metadata, predict)


if __name__ == "__main__":
    main()
