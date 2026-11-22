"""Member B: reproducible full-cache/SnapKV runs and observation-window inspection.

No truncation. Uses C's eval.data/prompt/metrics when all three are available;
otherwise the official LongBench template/metric below are a standalone fallback.
A tuning gate always requires C's explicit, validated 20/180 split manifest.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import importlib.util
import json
import platform
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Official LongBench v1, LongBench/config/dataset2prompt.json (THUDM/LongBench).
# https://github.com/THUDM/LongBench/blob/main/LongBench/config/dataset2prompt.json
PROMPT = ('Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine '
          'which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n'
          '{input}\n\nPlease enter the number of the paragraph that the abstract is from. '
          'The answer format must be like "Paragraph 1", "Paragraph 2", etc.\n\nThe answer is: ')


def load_examples(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    ids = []
    for row in rows:
        if not all(k in row for k in ('_id', 'input', 'context', 'answers')):
            raise ValueError('Each example needs _id, input, context, answers')
        if not isinstance(row['_id'], str) or not row['_id']:
            raise ValueError('Example IDs must be nonempty strings')
        if not all(isinstance(row[k], str) and row[k] for k in ('input', 'context')):
            raise ValueError('input and context must be nonempty strings')
        if not isinstance(row['answers'], list) or not row['answers']:
            raise ValueError('answers must be a nonempty list')
        for answer in row['answers']:
            if not isinstance(answer, str) or not re.search(r'Paragraph (\d+)', answer):
                raise ValueError(f'Invalid reference answer: {answer!r}')
        ids.append(row['_id'])
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate example IDs')
    return rows


def build_input_ids(tok, example):
    return tok.apply_chat_template([{'role': 'user', 'content': PROMPT.format(**example)}],
                                   add_generation_prompt=True, return_tensors='pt', truncation=False)


def retrieval_score(prediction, ground_truth):
    """LongBench metrics.py retrieval_score semantics, including fractional scores.

    https://github.com/THUDM/LongBench/blob/main/LongBench/metrics.py
    """
    target = re.findall(r'Paragraph (\d+)', ground_truth)[0]
    numbers = re.findall(r'\d+', prediction)
    return sum(number == target for number in numbers) / len(numbers) if numbers else 0.0


def adapters(mode):
    if mode == 'builtin':
        return load_examples, build_input_ids, retrieval_score, 'builtin-longbench-v1'
    # Do not mask import errors in C's code as a successful fallback.
    files = [ROOT / 'eval' / f'{name}.py' for name in ('data', 'prompt', 'metrics')]
    if all(p.exists() for p in files):
        data, prompt, metrics = [importlib.import_module('eval.' + name)
                                 for name in ('data', 'prompt', 'metrics')]
        return data.load_examples, prompt.build_input_ids, metrics.retrieval_score, 'member-c'
    if mode == 'team':
        raise FileNotFoundError('Member C eval/data.py, prompt.py and metrics.py are required')
    return load_examples, build_input_ids, retrieval_score, 'builtin-longbench-v1'


def read_splits(path, examples):
    if path is None:
        return None
    splits = json.loads(Path(path).read_text())
    all_ids = {e['_id'] for e in examples}
    tune, test = splits['tune'], splits['test']
    if len(tune) != 20 or len(test) != 180:
        raise ValueError('Splits must contain exactly 20 tune and 180 test IDs')
    if len(set(tune + test)) != 200 or set(tune + test) != all_ids:
        raise ValueError('Splits must be disjoint, unique, and cover the complete dataset')
    return splits


def select_examples(examples, splits, split):
    if split == 'all':
        return examples
    if splits is None:
        raise ValueError('--splits is required for tune/test; never infer a tuning split')
    by_id = {e['_id']: e for e in examples}
    return [by_id[i] for i in splits[split]]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_results(path, run_id):
    latest = {}
    if not Path(path).exists():
        return latest
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f'Invalid result line {number}; repair the interrupted line before resuming') from exc
        if row.get('run_id') != run_id:
            raise ValueError('Output belongs to a different run/configuration; choose a new --out')
        latest[row['id']] = row
    return latest


def summarize(rows, selected_ids, tune_ids=None, method='full'):
    selected = [rows[i] for i in selected_ids if i in rows]
    ok = [r for r in selected if r['status'] == 'ok']
    result = {'expected': len(selected_ids), 'recorded': len(selected), 'succeeded': len(ok),
              'failures': [{'id': r['id'], 'status': r['status'], 'error': r.get('error')}
                           for r in selected if r['status'] not in ('ok', 'inspected')],
              'accuracy_successful': sum(r['correct'] for r in ok) / len(ok) if ok else None,
              'mean_longbench_score_successful': sum(r['score'] for r in ok) / len(ok) if ok else None,
              'all_inputs_succeeded': len(ok) == len(selected_ids), 'tuning_gate': 'not_evaluated'}
    # Restrict gate to this run's selected IDs, even if a result file has other records.
    if method == 'full' and tune_ids and set(tune_ids).issubset(selected_ids):
        tune = [rows.get(i) for i in tune_ids]
        if len(tune) == 20 and all(r and r['status'] == 'ok' for r in tune):
            accuracy = sum(r['correct'] for r in tune) / 20
            result.update(tuning_accuracy=accuracy,
                          tuning_gate='pass' if accuracy >= 0.30 else 'below_30_percent')
        else:
            result['tuning_gate'] = 'incomplete'
    return result


def inspect_window(tok, ids, example):
    """Report exact last-token text and token offsets of the abstract when possible."""
    token_ids = ids[0].tolist()
    rendered = tok.decode(token_ids, skip_special_tokens=False)
    start = rendered.rfind(example['input'])
    boundaries = None
    if start >= 0 and getattr(tok, 'is_fast', False):
        enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
        if enc['input_ids'] == token_ids:
            end = start + len(example['input'])
            overlap = [i for i, (a, b) in enumerate(enc['offset_mapping']) if b > start and a < end]
            if overlap:
                boundaries = (min(overlap), max(overlap) + 1)
    windows = {}
    for w in (32, 64, 128):
        left = max(0, len(token_ids) - w)
        windows[str(w)] = {'text': tok.decode(token_ids[left:], skip_special_tokens=False),
                           'abstract_tokens': (max(0, boundaries[1] - max(left, boundaries[0]))
                                               if boundaries else None)}
    return {'id': example['_id'], 'n_input_tokens': len(token_ids),
            'abstract_token_start': boundaries[0] if boundaries else None,
            'abstract_token_end': boundaries[1] if boundaries else None,
            'tokens_after_abstract': len(token_ids) - boundaries[1] if boundaries else None,
            'windows': windows}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=ROOT / 'data/passage_retrieval_en.jsonl')
    ap.add_argument('--splits', type=Path, help='C-owned JSON containing tune/test ID lists')
    ap.add_argument('--split', choices=['all', 'tune', 'test'], default='all')
    ap.add_argument('--adapter', choices=['auto', 'team', 'builtin'], default='auto')
    ap.add_argument('--model', default='Qwen/Qwen2.5-1.5B-Instruct')
    ap.add_argument('--revision', default='main', help='Resolved model commit is saved in metadata')
    ap.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default=None)
    ap.add_argument('--prefill-chunk-size', type=int, default=None,
                    help='Query rows per attention call; default 128 on MPS, 0 elsewhere')
    ap.add_argument('--dtype', choices=['float16', 'float32', 'bfloat16'], default='float16')
    ap.add_argument('--method', choices=['full', 'snapkv'], default='full')
    ap.add_argument('--budget', type=int, default=512)
    ap.add_argument('--window', type=int, choices=[32, 64, 128], default=32)
    ap.add_argument('--max-new-tokens', type=int, default=32)
    ap.add_argument('--limit', type=int, help='Debug subset only; not a completed experiment')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/full_cache.jsonl')
    ap.add_argument('--retry-failures', action='store_true')
    ap.add_argument('--inspect-only', action='store_true', help='Tokenize all selected prompts, no model weights')
    args = ap.parse_args(argv)
    if args.max_new_tokens < 1 or args.budget < 1 or (args.limit is not None and args.limit < 1):
        ap.error('max-new-tokens, budget, limit must be positive')

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from kvcomp import make_config
    from kvcomp.attention import ATTN_NAME, register
    from kvcomp.runner import generate, pick_device, _logits_kwargs

    loader, builder, metric, adapter_name = adapters(args.adapter)
    examples = loader(args.data)
    # Validate even when the supplied loader is Member C's implementation.
    validated = load_examples(args.data)
    if examples != validated or len(examples) != 200:
        raise ValueError('Expected the unmodified 200-example PassageRetrieval-en dataset')
    splits = read_splits(args.splits, examples)
    selected = select_examples(examples, splits, args.split)
    if args.limit:
        selected = selected[:args.limit]
    torch.manual_seed(576)
    device = args.device or pick_device()
    config = AutoConfig.from_pretrained(args.model, revision=args.revision)
    revision = getattr(config, '_commit_hash', None) or args.revision
    tok = AutoTokenizer.from_pretrained(args.model, revision=revision)
    cfg = make_config(args.method, budget_per_head=args.budget, window=args.window)
    chunk_size = args.prefill_chunk_size if args.prefill_chunk_size is not None else (128 if device == 'mps' else 0)
    if chunk_size < 0:
        ap.error('prefill-chunk-size must be nonnegative')
    context_limit = config.max_position_embeddings
    args.out.parent.mkdir(parents=True, exist_ok=True)
    code_paths = sorted((ROOT / 'kvcomp').glob('*.py')) + [Path(__file__)]
    if adapter_name == 'member-c':
        code_paths += sorted((ROOT / 'eval').glob('*.py'))
    metadata = {'model': args.model, 'revision': revision, 'device': device, 'dtype': args.dtype,
                'torch': torch.__version__, 'transformers': transformers.__version__,
                'python': platform.python_version(), 'adapter': adapter_name,
                'data_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
                'splits': splits, 'selected_ids': [e['_id'] for e in selected],
                'config': cfg.to_dict(), 'max_new_tokens': args.max_new_tokens,
                'inspect_only': args.inspect_only, 'seed': 576, 'prefill_chunk_size': chunk_size,
                'code': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in code_paths}}
    metadata = json.loads(json.dumps(metadata))  # canonicalize tuples for resume comparison
    run_id = fingerprint(metadata)
    rows = read_results(args.out, run_id)
    meta_path = args.out.with_suffix('.meta.json')
    if meta_path.exists() and json.loads(meta_path.read_text()) != metadata:
        raise ValueError('Metadata differs; use a new --out')
    meta_path.write_text(json.dumps(metadata, indent=2) + '\n')

    model = None
    windows = []
    with args.out.open('a') as output:
        for index, example in enumerate(selected):
            eid = example['_id']
            old = rows.get(eid)
            if old and (old['status'] in ('ok', 'inspected') or not args.retry_failures):
                continue
            row = {'id': eid, 'run_id': run_id, 'method': args.method, 'answer': example['answers'],
                   'n_input_tokens': None, 'peak_memory_bytes': None, 'ttft_s': None,
                   'oom': False, 'truncated': False}
            start = time.perf_counter()
            try:
                ids = builder(tok, example)
                if ids.ndim != 2 or ids.shape[0] != 1 or not ids.shape[1]:
                    raise ValueError('Prompt builder must return nonempty [1, N] input_ids')
                # The team's prompt must match the untruncated official template exactly.
                if not torch.equal(ids.cpu(), build_input_ids(tok, example).cpu()):
                    raise ValueError('Team prompt differs from the official untruncated chat prompt')
                row['n_input_tokens'] = n = ids.shape[1]
                if index < 3:
                    windows.append(inspect_window(tok, ids, example))
                if n + args.max_new_tokens > context_limit:
                    row.update(status='context_limit', error=f'{n} + {args.max_new_tokens} > {context_limit}')
                elif args.inspect_only:
                    row['status'] = 'inspected'
                else:
                    if args.method == 'snapkv' and min(n, args.window + 4) > args.budget:
                        raise ValueError('Protected tokens exceed the budget')
                    if model is None:
                        register()
                        implementation = ATTN_NAME
                        if chunk_size:
                            from kvcomp.member_b_attention import register_chunked
                            implementation = register_chunked(chunk_size)
                        model = AutoModelForCausalLM.from_pretrained(
                            args.model, revision=revision, torch_dtype=getattr(torch, args.dtype),
                            attn_implementation=implementation).to(device).eval()
                        if not _logits_kwargs(model):
                            raise RuntimeError('Model lacks last-position-only logits support')
                    if device == 'cuda':
                        torch.cuda.reset_peak_memory_stats(model.device)
                    pred, stats = generate(model, tok, ids, cfg, max_new_tokens=args.max_new_tokens)
                    if stats['n_input_tokens'] != n:
                        raise RuntimeError('Inference input length changed')
                    score = max(metric(pred, answer) for answer in example['answers'])
                    row.update(stats, status='ok', pred=pred, score=score, correct=score == 1.0)
                    if device == 'cuda':
                        row['peak_memory_bytes'] = torch.cuda.max_memory_allocated(model.device)
                    row['memory_measurement'] = 'cuda_peak_allocated' if device == 'cuda' else 'unavailable'
                    # FP16 equivalent cache accounting excludes weights and workspaces.
                    unit_bytes = 4 * (config.hidden_size // config.num_attention_heads)
                    heads = config.num_hidden_layers * config.num_key_value_heads
                    row['estimated_prefill_kv_bytes'] = stats.get('used_units', heads * n) * unit_bytes
            except Exception as exc:
                is_oom = isinstance(exc, (torch.OutOfMemoryError, MemoryError)) or 'out of memory' in str(exc).lower()
                row.update(status='oom' if is_oom else 'error', oom=is_oom,
                           error=f'{type(exc).__name__}: {exc}')
                if device == 'cuda' and model is not None:
                    row['peak_memory_bytes'] = torch.cuda.max_memory_allocated(model.device)
                gc.collect()
                if device == 'cuda':
                    torch.cuda.empty_cache()
                elif device == 'mps':
                    torch.mps.empty_cache()
            row['elapsed_s'] = time.perf_counter() - start
            output.write(json.dumps(row) + '\n')
            output.flush()
            rows[eid] = row
            print(f'{index+1}/{len(selected)} {eid}: {row["status"]}, '
                  f'{row["n_input_tokens"]} tokens, {row["elapsed_s"]:.1f}s', flush=True)
    if windows:
        args.out.with_suffix('.windows.json').write_text(json.dumps(windows, indent=2) + '\n')
    summary = summarize(rows, metadata['selected_ids'], splits['tune'] if splits else None, args.method)
    if args.inspect_only:
        summary['inspection_only'] = True
        summary['inspected'] = sum(r['status'] == 'inspected' for r in rows.values())
        summary['all_prompts_within_context'] = summary['inspected'] == len(selected)
    args.out.with_suffix('.summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
    return 0 if all(rows[i]['status'] in ('ok', 'inspected') for i in metadata['selected_ids']) else 1


if __name__ == '__main__':
    raise SystemExit(main())
