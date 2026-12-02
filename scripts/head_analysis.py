"""Which KV heads find the answer, how entropy ranks them, and what each method keeps there.

Runs ONE full prefill per tuning example (no generation), captures the instruction-window
scores of all 56 KV heads, and for every head records
  * entropy H of its raw scores over the candidate tokens (what component A uses);
  * gold share: the fraction of its candidate attention that falls on the gold paragraph
    (high gold share = a "retrieval head" for this task);
  * for each method: the head's budget and the fraction of gold-paragraph tokens it keeps.

    python scripts/head_analysis.py --device cuda --out results/head_analysis.csv

Tuning examples only: this is an explanatory analysis, not a new held-out experiment.
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ABSTRACT_MARKER = "The following is an abstract."


def gold_char_span(rendered, k):
    """[start, end) characters of 'Paragraph k: ...' in the context part of the rendered prompt."""
    ctx_end = rendered.rindex(ABSTRACT_MARKER)
    head = f"Paragraph {k}: "
    starts = [m.start() for m in re.finditer(re.escape(head), rendered[:ctx_end])]
    if len(starts) != 1:
        raise ValueError(f"expected one {head!r} in the context, found {len(starts)}; "
                         f"context starts with {rendered[:300]!r}")
    start = starts[0]
    nxt = re.compile(r"Paragraph \d+: ").search(rendered, start + len(head), ctx_end)
    return start, (nxt.start() if nxt else ctx_end)


def rank_avg(x):
    """Ranks starting at 1, ties get their average rank."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(a, b):
    ra, rb = rank_avg(a), rank_avg(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def main(argv=None):
    import torch

    from eval.data import load_examples, load_split
    from eval.prompt import _messages, build_input_ids, instruction_span
    from kvcomp import make_config
    from kvcomp.attention import STATE
    from kvcomp.planner import build_plan
    from kvcomp.runner import _logits_kwargs, load_model
    from kvcomp.scoring import head_entropy
    from scripts.failure_modes import gold_paragraph

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", default=str(ROOT / "data/passage_retrieval_en.jsonl"))
    ap.add_argument("--splits", default=str(ROOT / "data/splits.json"))
    ap.add_argument("--split", default="tune")
    ap.add_argument("--device", default=None)
    ap.add_argument("--budget", type=int, default=512)
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--top", type=int, default=5, help="number of retrieval heads to show")
    ap.add_argument("--out", default=str(ROOT / "results/head_analysis.csv"))
    args = ap.parse_args(argv)

    base = dict(budget_per_head=args.budget, window=args.window, exact_budget=True)
    configs = {
        "snapkv": make_config("snapkv", **base),
        "a_only_0.25": make_config("a_only", alpha=0.25, **base),
        "a_only_0.5": make_config("a_only", alpha=0.5, **base),
        "a_only_1.0": make_config("a_only", alpha=1.0, **base),
        "b_only": make_config("b_only", **base),
        "a_plus_b_0.25": make_config("a_plus_b", alpha=0.25, **base),
    }

    model, tok = load_model(args.model, device=args.device)
    cfg0 = model.config
    n_layers, n_kv = cfg0.num_hidden_layers, cfg0.num_key_value_heads
    head_dim = getattr(cfg0, "head_dim", None) or cfg0.hidden_size // cfg0.num_attention_heads

    examples = load_split(args.splits, load_examples(args.data), args.split)
    rows = []
    for ex in examples:
        ids = build_input_ids(tok, ex)
        n = ids.shape[1]
        span = instruction_span(tok, ex, ids)

        rendered = tok.apply_chat_template(_messages(ex), add_generation_prompt=True, tokenize=False)
        enc = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        if enc["input_ids"] != ids[0].tolist():
            raise ValueError("re-tokenized prompt does not match the evaluated prompt")
        k = gold_paragraph(ex)
        cs, ce = gold_char_span(rendered, k)
        gold_tok = [i for i, (a, b) in enumerate(enc["offset_mapping"]) if a < ce and b > cs]
        c0, c1 = 4, n - args.window
        g0, g1 = max(gold_tok[0], c0), min(gold_tok[-1] + 1, c1)

        STATE.reset()
        STATE.window = args.window
        STATE.observation_span = span
        STATE.mode = "capture"
        try:
            with torch.no_grad():
                model(input_ids=ids.to(model.device), use_cache=False, **_logits_kwargs(model))
            raw = [STATE.raw_scores[i] for i in range(n_layers)]
        finally:
            STATE.reset()

        ent = torch.stack([head_entropy(r, c0, c1) for r in raw]).cpu().numpy()
        share = torch.stack([r[:, g0:g1].sum(-1) / r[:, c0:c1].sum(-1).clamp_min(1e-12)
                             for r in raw]).cpu().numpy()
        plans = {}
        for name, cfg in configs.items():
            prec, st = build_plan(raw, cfg, head_dim=head_dim)
            kept = torch.stack([(p[:, g0:g1] > 0).float().mean(-1) for p in prec]).cpu().numpy()
            plans[name] = (np.asarray(st["head_budget_units"]), kept)
        for l in range(n_layers):
            for h in range(n_kv):
                row = dict(example=ex["_id"], gold=k, n_tokens=n, gold_tokens=g1 - g0,
                           layer=l, head=h, entropy=float(ent[l, h]), gold_share=float(share[l, h]))
                for name, (bud, kept) in plans.items():
                    row[f"budget_{name}"] = float(bud[l, h])
                    row[f"gold_kept_{name}"] = float(kept[l, h])
                rows.append(row)
        print(f"{ex['_id'][:8]}  {n} tokens  gold paragraph {k} ({g1 - g0} tokens)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {args.out}\n")
    summarize(rows, list(configs), args.top)


def summarize(rows, config_names, top=5):
    ent = np.array([r["entropy"] for r in rows])
    share = np.array([r["gold_share"] for r in rows])
    print(f"Spearman(entropy, gold share) over all example-head pairs: {spearman(ent, share):+.3f}")
    per_ex = []
    for ex in sorted({r["example"] for r in rows}):
        sub = [r for r in rows if r["example"] == ex]
        per_ex.append(spearman([r["entropy"] for r in sub], [r["gold_share"] for r in sub]))
    print(f"  mean of per-example correlations: {np.mean(per_ex):+.3f} "
          f"(negative in {sum(c < 0 for c in per_ex)}/{len(per_ex)} examples)")

    heads = sorted({(r["layer"], r["head"]) for r in rows})
    stats = {}
    for lh in heads:
        sub = [r for r in rows if (r["layer"], r["head"]) == lh]
        stats[lh] = {key: np.mean([r[key] for r in sub]) for key in sub[0] if key not in ("example",)}
    ent_rank = dict(zip(heads, rank_avg([stats[lh]["entropy"] for lh in heads])))
    by_share = sorted(heads, key=lambda lh: -stats[lh]["gold_share"])
    ret = by_share[:top]

    print(f"\nTop {top} retrieval heads (highest mean gold share); entropy rank 1 = lowest of {len(heads)}")
    print(f"{'layer.head':10s} {'gold share':>10s} {'entropy':>8s} {'H rank':>7s} "
          + " ".join(f"{('budget ' + c):>18s}" for c in config_names))
    for lh in ret:
        s = stats[lh]
        print(f"{f'{lh[0]}.{lh[1]}':10s} {s['gold_share']:10.3f} {s['entropy']:8.2f} {ent_rank[lh]:7.0f} "
              + " ".join(f"{s['budget_' + c]:18.0f}" for c in config_names))

    print("\nShare of gold-paragraph tokens kept (mean over examples)")
    print(f"{'method':16s} {'all heads':>10s} {f'top {top} retrieval':>16s}")
    for c in config_names:
        all_kept = np.mean([r[f"gold_kept_{c}"] for r in rows])
        ret_kept = np.mean([r[f"gold_kept_{c}"] for r in rows if (r["layer"], r["head"]) in ret])
        print(f"{c:16s} {all_kept:10.1%} {ret_kept:16.1%}")


if __name__ == "__main__":
    main()