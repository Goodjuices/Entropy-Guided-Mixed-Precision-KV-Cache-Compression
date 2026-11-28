"""Accuracy and agreement with Full FP16 for tuning runs (Stage 5 protocol).

    python scripts/tune_report.py --full results/<full_tune>.jsonl "results/tune_d1_*.jsonl"

Wildcards are expanded by the script itself, so the same command works in bash and PowerShell.
"""
import argparse
import glob
import json
import re


def load_rows(path):
    """id -> row, skipping lines without a prediction (e.g. metadata)."""
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "pred" not in row:
                continue
            rows[row.get("id", row.get("_id"))] = row
    return rows


def paragraph(pred):
    """Paragraph number named in a prediction, or None."""
    m = re.search(r"Paragraph\s*(\d+)", pred, flags=re.IGNORECASE)
    if m is None:
        m = re.search(r"(\d+)", pred)
    return int(m.group(1)) if m else None


def is_correct(row):
    if "correct" in row:
        return bool(row["correct"])
    return row.get("score") == 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True, help="Full FP16 results on the same split")
    ap.add_argument("runs", nargs="+", help="result files or wildcard patterns")
    args = ap.parse_args(argv)

    full = load_rows(args.full)
    files = sorted({p for pattern in args.runs for p in (glob.glob(pattern) or [pattern])})
    print(f"Full: {sum(map(is_correct, full.values()))}/{len(full)} correct  ({args.full})\n")
    print(f"{'file':55s} {'n':>3s} {'correct':>8s} {'agree w/ Full':>14s}")
    for path in files:
        rows = load_rows(path)
        if set(rows) != set(full):
            print(f"{path:55s}  WARNING: ids differ from the Full file ({len(rows)} vs {len(full)})")
        common = [i for i in rows if i in full]
        correct = sum(is_correct(rows[i]) for i in common)
        agree = sum(paragraph(rows[i]["pred"]) == paragraph(full[i]["pred"]) for i in common)
        print(f"{path:55s} {len(common):3d} {correct:4d}/{len(common):<3d} {agree:7d}/{len(common):<3d}")


if __name__ == "__main__":
    main()