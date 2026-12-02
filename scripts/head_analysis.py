"""Where each KV head looks, how entropy ranks it, and what each method keeps there.

Runs ONE full prefill per tuning example (no generation), captures the instruction-window
scores of all 56 KV heads, and for every head records
  * entropy H of its raw scores over the candidate tokens (what component A uses);
  * for two regions -- the gold paragraph and the abstract (the "question") -- the share of
    the head's candidate attention that falls on the region, and the LIFT: share divided by
    the region's share of candidate tokens (1 = no preference, as with uniform attention);
  * for each method: the head's budget and the fraction of candidate, gold-paragraph and
    abstract tokens it keeps.

Hypothesis under test: low-entropy heads concentrate on the abstract (lift >> 1), and
component A, by cutting their budget, keeps fewer abstract tokens in exactly those heads.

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
REGIONS = ("gold", "abstract")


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


def abstract_char_span(rendered, instruction):
    """[start, end) characters of the abstract: after the abstract marker, before the instruction."""
    start = rendered.rindex(ABSTRACT_MARKER) + len(ABSTRACT_MARKER)
    end = rendered.rindex(instruction)
    if not start < end:
        raise ValueError("abstract not found between the marker and the answer instruction")
    return start, end


def char_to_token_span(offsets, cs, ce):
    toks = [i for i, (a, b) in enumerate(offsets) if a < ce and b > cs]
    if not toks:
        raise ValueError("no tokens overlap the character span")
    return toks[0], toks[-1] + 1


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
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(np.corrcoef(rank_avg(a[ok]), rank_avg(b[ok]))[0, 1])


def main(argv=None):
    import torch

    from eval.data import load_examples, load_split
    from eval.prompt import ANSWER_INSTRUCTION, _messages, build_input_ids, instruction_span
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
        offsets = enc["offset_mapping"]
        c0, c1 = 4, n - args.window
        k = gold_paragraph(ex)
        spans = {"gold": char_to_token_span(offsets, *gold_char_span(rendered, k)),
                 "abstract": char_to_token_span(offsets, *abstract_char_span(rendered, ANSWER_INSTRUCTION))}
        # only the part of each region that is a candidate (not protected) can be evicted
        spans = {r: (max(s, c0), min(e, c1)) for r, (s, e) in spans.items()}
        sizes = {r: max(0, e - s) for r, (s, e) in spans.items()}
        if sizes["gold"] == 0:
            raise ValueError(f"gold paragraph of {ex['_id']} is outside the candidate range")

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
        total = torch.stack([r[:, c0:c1].sum(-1).clamp_min(1e-12) for r in raw])
        share = {}
        for reg, (s, e) in spans.items():
            if sizes[reg] == 0:
                share[reg] = np.full((n_layers, n_kv), np.nan)
            else:
                share[reg] = (torch.stack([r[:, s:e].sum(-1) for r in raw]) / total).cpu().numpy()

        def kept_frac(prec, s, e):
            if e <= s:
                return np.full((n_layers, n_kv), np.nan)
            return torch.stack([(p[:, s:e] > 0).float().mean(-1) for p in prec]).cpu().numpy()

        plans = {}
        for name, cfg in configs.items():
            prec, st = build_plan(raw, cfg, head_dim=head_dim)
            plans[name] = dict(budget=np.asarray(st["head_budget_units"]),
                               cand=kept_frac(prec, c0, c1),
                               **{reg: kept_frac(prec, *spans[reg]) for reg in REGIONS})

        n_cand = c1 - c0
        for l in range(n_layers):
            for h in range(n_kv):
                row = dict(example=ex["_id"], gold=k, n_tokens=n, n_candidates=n_cand,
                           layer=l, head=h, entropy=float(ent[l, h]))
                for reg in REGIONS:
                    row[f"{reg}_tokens"] = sizes[reg]
                    row[f"{reg}_share"] = float(share[reg][l, h])
                    row[f"{reg}_lift"] = float(share[reg][l, h] / (sizes[reg] / n_cand)) if sizes[reg] else np.nan
                for name, p in plans.items():
                    row[f"budget_{name}"] = float(p["budget"][l, h])
                    row[f"cand_kept_{name}"] = float(p["cand"][l, h])
                    for reg in REGIONS:
                        row[f"{reg}_kept_{name}"] = float(p[reg][l, h])
                rows.append(row)
        print(f"{ex['_id'][:8]}  {n} tokens  gold paragraph {k} ({sizes['gold']} tokens)  "
              f"abstract {sizes['abstract']} candidate tokens")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {len(rows)} rows to {args.out}\n")
    summarize(rows, list(configs))


def summarize(rows, config_names):
    col = lambda key, sub=rows: np.array([float(r[key]) for r in sub])
    ent = col("entropy")

    print("1) Does entropy track where a head looks?  Spearman over all example-head pairs")
    for reg in REGIONS:
        print(f"   entropy vs {reg:8s} lift: {spearman(ent, col(f'{reg}_lift')):+.3f}")

    # Heads split into thirds by their mean entropy over the examples
    heads = sorted({(int(r["layer"]), int(r["head"])) for r in rows})
    by_head = {lh: [r for r in rows if (int(r["layer"]), int(r["head"])) == lh] for lh in heads}
    mean_ent = {lh: col("entropy", by_head[lh]).mean() for lh in heads}
    ordered = sorted(heads, key=lambda lh: mean_ent[lh])
    third = len(heads) // 3
    groups = {"low-entropy": ordered[:third], "middle": ordered[third:len(heads) - third],
              "high-entropy": ordered[len(heads) - third:]}

    def grp(lh_list):
        return [r for lh in lh_list for r in by_head[lh]]

    print("\n2) Head groups (thirds by mean entropy): where they look, and their budgets")
    print(f"   {'group':13s} {'heads':>5s} {'layers':>12s} {'entropy':>8s} {'gold lift':>10s} "
          f"{'abstr lift':>11s} " + " ".join(f"{'bud ' + c:>17s}" for c in config_names))
    for g, lhs in groups.items():
        sub = grp(lhs)
        layers = sorted({lh[0] for lh in lhs})
        print(f"   {g:13s} {len(lhs):5d} {f'{layers[0]}-{layers[-1]}':>12s} {col('entropy', sub).mean():8.2f} "
              f"{np.nanmean(col('gold_lift', sub)):10.2f} {np.nanmean(col('abstract_lift', sub)):11.2f} "
              + " ".join(f"{col('budget_' + c, sub).mean():17.0f}" for c in config_names))

    print("\n3) Share of tokens kept: all candidates / gold paragraph / abstract")
    print(f"   {'method':15s} {'group':13s} {'all':>7s} {'gold':>7s} {'abstract':>9s} {'gold enrich':>12s} {'abstr enrich':>13s}")
    for c in config_names:
        for g, sub in (("all heads", rows), *((g, grp(lhs)) for g, lhs in groups.items())):
            a = np.nanmean(col(f"cand_kept_{c}", sub))
            gk = np.nanmean(col(f"gold_kept_{c}", sub))
            ak = np.nanmean(col(f"abstract_kept_{c}", sub))
            print(f"   {c:15s} {g:13s} {a:7.1%} {gk:7.1%} {ak:9.1%} {gk / a:12.2f} {ak / a:13.2f}")

    print("\n   Hypothesis check (low-entropy heads):")
    low = grp(groups["low-entropy"])
    lift = np.nanmean(col("abstract_lift", low))
    snap = np.nanmean(col("abstract_kept_snapkv", low))
    print(f"   (a) abstract lift of low-entropy heads = {lift:.2f}  (hypothesis needs >> 1)")
    for c in config_names:
        if c != "snapkv":
            print(f"   (b) abstract kept in low-entropy heads: snapkv {snap:.1%} -> {c} "
                  f"{np.nanmean(col(f'abstract_kept_{c}', low)):.1%}")


if __name__ == "__main__":
    main()