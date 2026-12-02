"""How compressed methods fail: default answers, agreement breakdown, answer position.

Reads result files that hold one or several (method, budget) runs -- per-run files and
combined files both work -- and compares each run with Full FP16 on the same examples.

    python scripts/failure_modes.py --full results/member_c_full_test.jsonl "results/test_*.jsonl"

For every run it reports
  * wrong answers, and how many of them name Paragraph 1 (the model's fallback answer);
  * agreement with Full split into "both correct" and "both wrong" (same wrong paragraph);
  * Full-correct answers kept and Full-wrong answers recovered;
  * accuracy by where the gold paragraph sits in the context (paragraphs 1-10, 11-20, 21-30).
"""
import argparse
import glob
import json
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_report import is_correct, paragraph  # noqa: E402

POSITION_BINS = ((1, 10), (11, 20), (21, 30))


def gold_paragraph(row):
    ans = row.get("answer", row.get("answers"))
    if isinstance(ans, list):
        ans = ans[0]
    return paragraph(str(ans)) if ans is not None else None


def load_runs(paths, default_label=None):
    """(method, budget) -> {id: row}. Rows without method/budget are labelled by file name."""
    runs = defaultdict(dict)
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if "pred" not in row:
                    continue
                key = (row.get("method") or default_label or os.path.basename(path), row.get("budget"))
                rid = row.get("id", row.get("_id"))
                if rid in runs[key]:
                    raise ValueError(f"duplicate id {rid} for run {key} (in {path})")
                runs[key][rid] = row
    return runs


def summarize(rows, full):
    ids = sorted(set(rows) & set(full))
    s = Counter(n=len(ids))
    wrong_preds = Counter()
    pos_total, pos_correct = Counter(), Counter()
    for i in ids:
        r, f = rows[i], full[i]
        ok, f_ok = is_correct(r), is_correct(f)
        p, fp = paragraph(r["pred"]), paragraph(f["pred"])
        s["correct"] += ok
        if not ok:
            s["wrong"] += 1
            s["wrong_p1"] += p == 1
            s["invalid"] += p is None
            wrong_preds[p] += 1
        if p == fp:
            s["agree"] += 1
            s["agree_both_correct"] += ok and f_ok
            s["agree_both_wrong"] += (not ok) and (not f_ok)
            s["agree_both_wrong_p1"] += (not ok) and (not f_ok) and p == 1
        s["full_correct_kept"] += ok and f_ok
        s["full_wrong_recovered"] += ok and not f_ok
        g = gold_paragraph(r)
        for lo, hi in POSITION_BINS:
            if g is not None and lo <= g <= hi:
                pos_total[(lo, hi)] += 1
                pos_correct[(lo, hi)] += ok
    top = wrong_preds.most_common(1)
    s["top_wrong_paragraph"], s["top_wrong_count"] = top[0] if top else (None, 0)
    return s, pos_total, pos_correct


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True, help="Full FP16 results on the same examples")
    ap.add_argument("runs", nargs="+", help="result files or wildcard patterns")
    ap.add_argument("--out", help="optional JSON file for the numbers")
    args = ap.parse_args(argv)

    full_runs = load_runs([args.full], default_label="full")
    if len(full_runs) != 1:
        raise ValueError("the --full file must hold exactly one run")
    full = next(iter(full_runs.values()))
    files = sorted({p for pattern in args.runs for p in (glob.glob(pattern) or [pattern])})
    runs = load_runs(files)

    order = {"snapkv": 0, "a_only": 1, "b_only": 2, "a_plus_b": 3}
    keys = sorted(runs, key=lambda k: (k[1] if k[1] is not None else 0, order.get(k[0], 9), str(k[0])))
    table = [("full", None, *summarize(full, full))] + [(m, b, *summarize(runs[(m, b)], full)) for m, b in keys]

    print(f"{'run':16s} {'n':>4s} {'correct':>8s} {'wrong':>6s} {'->P1':>5s} {'P1 %':>5s} "
          f"{'agree':>6s} {'both ok':>8s} {'both bad':>9s} {'(P1)':>5s} {'kept':>5s} {'recov':>6s}")
    for m, b, s, _, _ in table:
        label = m if b is None else f"{m} {b}"
        share = 100 * s["wrong_p1"] / s["wrong"] if s["wrong"] else 0.0
        print(f"{label:16s} {s['n']:4d} {s['correct']:8d} {s['wrong']:6d} {s['wrong_p1']:5d} {share:5.0f} "
              f"{s['agree']:6d} {s['agree_both_correct']:8d} {s['agree_both_wrong']:9d} "
              f"{s['agree_both_wrong_p1']:5d} {s['full_correct_kept']:5d} {s['full_wrong_recovered']:6d}")
        if s["invalid"]:
            print(f"{'':16s} WARNING: {s['invalid']} predictions name no paragraph")

    print("\naccuracy by gold paragraph position (correct / examples)")
    print(f"{'run':16s} " + " ".join(f"{f'P{lo}-{hi}':>10s}" for lo, hi in POSITION_BINS))
    for m, b, _, tot, cor in table:
        label = m if b is None else f"{m} {b}"
        print(f"{label:16s} " + " ".join(f"{cor[bin_]:4d}/{tot[bin_]:<5d}" for bin_ in POSITION_BINS))

    if args.out:
        out = [{"method": m, "budget": b, **dict(s),
                "by_position": {f"{lo}-{hi}": [cor[(lo, hi)], tot[(lo, hi)]] for lo, hi in POSITION_BINS}}
               for m, b, s, tot, cor in table]
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()