"""Member B: compare first-layer selections with NVIDIA kvpress on 3-5 prompts.

Provide the official snapkv_press.py via --reference-source. Only its score
method is loaded, avoiding optional kvpress/FlashAttention dependencies. This
executes that method verbatim with actual attention probabilities. The default
comparison is on real Qwen activations; --synthetic is a separate offline check.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch import nn
from torch.nn import functional as F

from kvcomp import make_config
from kvcomp.planner import build_plan
from kvcomp.scoring import window_scores
from scripts.run_full_cache import build_input_ids, load_examples


def load_reference(path):
    """Load score verbatim from the user-specified trusted upstream source file."""
    source = Path(path).read_text()
    tree = ast.parse(source)
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'SnapKVPress')
    score = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == 'score')
    scope = {'torch': torch, 'nn': nn, 'F': F}
    exec(compile(ast.Module(body=[score], type_ignores=[]), str(path), 'exec'), scope)
    return scope['score'], hashlib.sha256(source.encode()).hexdigest()


def compare(q, k, score_fn, window, budget):
    # Use FP32 for both scoring paths to isolate algorithm differences from dtype rounding.
    # q/k are the same post-RoPE activations seen by the model.
    q, k = q.float(), k.float()
    n, d, h = k.shape[-2], k.shape[-1], k.shape[1]
    groups = q.shape[1] // h
    logits = q @ k.repeat_interleave(groups, dim=1).transpose(-1, -2) / d ** 0.5
    logits += torch.triu(torch.full_like(logits, float('-inf')), diagonal=n-window+1)
    probabilities = logits.softmax(-1)
    module = SimpleNamespace(config=SimpleNamespace(num_attention_heads=h*groups))
    hidden = torch.empty(1, n, 0, device=k.device)
    ref_cfg = SimpleNamespace(window_size=window, kernel_size=5)
    reference = score_fn(ref_cfg, module, hidden, k, k, probabilities, {})[0]
    raw = window_scores(q, k, groups, d ** -0.5)
    precision, _ = build_plan([raw], make_config('snapkv', window=window, budget_per_head=budget))
    ours = precision[0] > 0
    reference_selected = torch.zeros_like(ours)
    reference_selected.scatter_(1, reference.topk(min(budget, n), dim=-1).indices, True)
    # An aligned kernel=1/no-sinks comparison must agree apart from cutoff ties.
    ref_cfg.kernel_size = 1
    aligned = score_fn(ref_cfg, module, hidden, k, k, probabilities, {})[0]
    aligned_plan, _ = build_plan([raw], make_config('snapkv', window=window,
                              budget_per_head=budget, n_sink=0, pool_kernel=1))
    difference = (raw[:, :-window] / window - aligned[:, :-window]).abs()
    scores_close = torch.allclose(raw[:, :-window] / window, aligned[:, :-window], rtol=1e-4, atol=1e-7)
    ref_aligned_keep = torch.zeros_like(ours)
    ref_aligned_keep.scatter_(1, aligned.topk(min(budget, n), dim=-1).indices, True)
    aligned_equal = torch.equal(aligned_plan[0] > 0, ref_aligned_keep)
    # Max pooling creates plateaus; topk and argsort can choose different ties.
    cutoff_ties = []
    for head in aligned:
        sorted_scores = head.sort(descending=True).values
        cutoff_ties.append(bool(budget < n and sorted_scores[budget-1] == sorted_scores[budget]))
    # A reference audit reports discrepancies, including numerical ones; it must
    # not hide them by relaxing tolerances until a comparison passes.
    return {'n_tokens': n, 'aligned_scores_match': bool(scores_close),
            'score_tolerance': {'rtol': 1e-4, 'atol': 1e-7},
            'aligned_max_abs_score_difference': difference.max().item(),
            'aligned_selection_overlap_per_head': ((aligned_plan[0] > 0) & ref_aligned_keep).sum(-1).tolist(),
            'aligned_selections_equal': aligned_equal,
            'aligned_cutoff_ties': cutoff_ties,
            'native_selection_overlap_per_head': (ours & reference_selected).sum(-1).tolist(),
            'ours_selected_per_head': [x.nonzero().flatten().tolist() for x in ours],
            'kvpress_selected_per_head': [x.nonzero().flatten().tolist() for x in reference_selected]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reference-source', type=Path, required=True)
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--data', type=Path, default=ROOT/'data/passage_retrieval_en.jsonl')
    ap.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    ap.add_argument('--revision', default='main')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'mps', 'cuda'])
    ap.add_argument('--examples', type=int, default=3, choices=[3, 4, 5])
    ap.add_argument('--window', type=int, default=64)
    ap.add_argument('--budget', type=int, default=512)
    ap.add_argument('--out', type=Path, default=ROOT/'results/snapkv_reference.json')
    args = ap.parse_args()
    if args.window < 1 or args.budget <= args.window + 4:
        ap.error('window must be positive; budget must exceed window + four sinks')
    score, source_sha = load_reference(args.reference_source)
    results = []
    revision = None
    if args.synthetic:
        for seed in range(args.examples):
            g = torch.Generator().manual_seed(seed)
            n = max(600, args.budget+100, args.window+100)
            q = torch.randn(1, 12, args.window, 16, generator=g)
            k = torch.randn(1, 2, n, 16, generator=g)
            results.append({'seed': seed, **compare(q, k, score, args.window, args.budget)})
    else:
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        import kvcomp.attention as attention
        attention.register()
        from kvcomp.member_b_attention import register_chunked
        import kvcomp.member_b_attention as chunked
        implementation = register_chunked(128) if args.device == 'mps' else attention.ATTN_NAME
        config = AutoConfig.from_pretrained(args.model, revision=args.revision)
        revision = getattr(config, '_commit_hash', None) or args.revision
        tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
        model = AutoModelForCausalLM.from_pretrained(args.model, revision=revision,
                torch_dtype=torch.float16, attn_implementation=implementation).to(args.device).eval()
        target = chunked if args.device == 'mps' else attention
        original = target.window_scores
        captured = {}
        def capture(q, k, groups, scale):
            # Only layer zero: keep the extra comparison small and on CPU.
            if not captured:
                captured['result'] = compare(q.cpu(), k.cpu(), score, args.window, args.budget)
            return original(q, k, groups, scale)
        target.window_scores = capture
        try:
            for example in load_examples(args.data)[:args.examples]:
                captured.clear()
                ids = build_input_ids(tok, example).to(args.device)
                if ids.shape[1] > config.max_position_embeddings:
                    raise ValueError('Prompt exceeds context; refusing truncation')
                attention.STATE.reset()
                attention.STATE.mode = 'capture'
                attention.STATE.window = args.window
                with torch.no_grad():
                    # First layer alone suffices to audit its Q/K/selection. Abort
                    # after its output so the audit need not run all 28 layers.
                    class LayerCaptured(Exception):
                        pass
                    def stop(*_):
                        raise LayerCaptured()
                    handle = model.model.layers[0].register_forward_hook(stop)
                    try:
                        model(ids, use_cache=True, logits_to_keep=1)
                    except LayerCaptured:
                        pass
                    finally:
                        handle.remove()
                results.append({'id': example['_id'], **captured['result']})
                print('Compared layer 0:', example['_id'], flush=True)
        finally:
            target.window_scores = original
            attention.STATE.reset()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'reference_url': 'https://github.com/NVIDIA/kvpress/blob/main/kvpress/presses/snapkv_press.py',
        'reference_sha256': source_sha, 'model': args.model if not args.synthetic else 'synthetic',
        'revision': revision, 'window': args.window, 'budget': args.budget,
        'scoring_dtype': 'float32', 'layer': 0 if not args.synthetic else None, 'results': results}, indent=2)+'\n')
    print('Saved', args.out)


if __name__ == '__main__':
    main()
