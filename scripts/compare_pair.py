"""Paired comparison of two result files on the same examples.

For correctness and for agreement with Full, prints how many examples only the left
method got right / only the right method got right, and the exact two-sided McNemar p-value.

    python scripts/compare_pair.py --full FULL.jsonl LEFT.jsonl RIGHT.jsonl
"""
import argparse
import os
import sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_report import is_correct, load_rows, paragraph  # noqa: E402


def mcnemar(left_only, right_only):
    n = left_only + right_only
    if n == 0:
        return 1.0
    k = min(left_only, right_only)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("left")
    ap.add_argument("right")
    args = ap.parse_args(argv)

    full, left, right = load_rows(args.full), load_rows(args.left), load_rows(args.right)
    ids = sorted(set(left) & set(right) & set(full))
    if len(ids) != len(full):
        print(f"WARNING: only {len(ids)} of {len(full)} ids are in all three files")

    tests = {
        "correct": lambda rows, i: is_correct(rows[i]),
        "agree with Full": lambda rows, i: paragraph(rows[i]["pred"]) == paragraph(full[i]["pred"]),
    }
    print(f"left : {args.left}\nright: {args.right}\nn = {len(ids)}")
    for name, ok in tests.items():
        l_only = sum(ok(left, i) and not ok(right, i) for i in ids)
        r_only = sum(ok(right, i) and not ok(left, i) for i in ids)
        l_tot = sum(ok(left, i) for i in ids)
        r_tot = sum(ok(right, i) for i in ids)
        print(f"  {name:16s} left {l_tot:3d}  right {r_tot:3d}  "
              f"left-only {l_only:3d}  right-only {r_only:3d}  p = {mcnemar(l_only, r_only):.4g}")


if __name__ == "__main__":
    main()