"""Confidence intervals and Holm-corrected McNemar tests for the final report.

    python scripts/report_stats.py results/member_c_experiment_results.json \
        results/member_c_heldout_requested_pairwise.txt

Inputs
  * the experiment summary JSON (held-out runs + McNemar counts of the pre-registered tests);
  * the output of scripts/compare_pair.py (extra pairs, accuracy and agreement with Full).

Two families of tests are corrected separately with Holm's method:
  * primary:     the 6 accuracy tests fixed in the proposal (budgets 512 and 1,024);
  * exploratory: every other distinct test (budget 256, B-component pairs, Full vs compressed,
                 agreement with Full). Duplicates of a test already counted are dropped.
p-values are recomputed from the discordant counts (exact two-sided McNemar).
"""
import argparse
import json
import re
from math import comb, sqrt

Z95 = 1.959963984540054
NAME = re.compile(r"(snapkv|a_only|b_only|a_plus_b)_b(\d+)")


def wilson(k, n, z=Z95):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def holm(ps):
    """Holm-adjusted p-values, same order as the input."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def run_label(path):
    m = NAME.search(path)
    if m:
        return m.group(1), int(m.group(2))
    if "full" in path:
        return "full", None
    raise ValueError(f"cannot tell the run from {path!r}")


def parse_pairwise(path):
    """Tests from compare_pair.py output: list of dicts."""
    tests, left, right = [], None, None
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("left :"):
                left = run_label(line.split(":", 1)[1].strip())
            elif line.startswith("right:"):
                right = run_label(line.split(":", 1)[1].strip())
            else:
                m = re.match(r"\s+(correct|agree with Full)\s+left\s+(\d+)\s+right\s+(\d+)\s+"
                             r"left-only\s+(\d+)\s+right-only\s+(\d+)", line)
                if m:
                    metric = "accuracy" if m.group(1) == "correct" else "agreement"
                    tests.append(dict(metric=metric, left=left, right=right,
                                      left_total=int(m.group(2)), right_total=int(m.group(3)),
                                      left_only=int(m.group(4)), right_only=int(m.group(5))))
    return tests


def fmt_run(r):
    m, b = r
    return m if b is None else f"{m} {b}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("summary_json")
    ap.add_argument("pairwise_txt")
    ap.add_argument("--out", help="optional JSON file for the numbers")
    args = ap.parse_args(argv)

    with open(args.summary_json, encoding="utf-8") as f:
        summary = json.load(f)

    # ---------- confidence intervals ----------
    full = summary["full_fp16"]["test"]
    rows = [("full", None, full["correct"], None, full["n"], "reference")]
    for r in sorted(summary["heldout"]["runs"], key=lambda r: (r["budget"], r["method"])):
        rows.append((r["method"], r["budget"], r["correct"], r["agrees_with_full"], r["n"], r["kind"]))
    print("95% Wilson intervals on the held-out set")
    print(f"{'run':16s} {'kind':13s} {'accuracy':>9s} {'95% CI':>15s} {'agree w/ Full':>14s} {'95% CI':>15s}")
    ci_out = []
    for m, b, k, a, n, kind in rows:
        lo, hi = wilson(k, n)
        line = f"{fmt_run((m, b)):16s} {kind:13s} {k / n:9.1%} {f'[{lo:.1%}, {hi:.1%}]':>15s}"
        entry = dict(method=m, budget=b, kind=kind, n=n, correct=k, accuracy_ci=[lo, hi])
        if a is not None:
            alo, ahi = wilson(a, n)
            line += f" {a / n:14.1%} {f'[{alo:.1%}, {ahi:.1%}]':>15s}"
            entry.update(agree=a, agreement_ci=[alo, ahi])
        print(line)
        ci_out.append(entry)

    # ---------- tests ----------
    primary, exploratory, seen = [], [], set()
    for t in summary["heldout"]["mcnemar_exact_two_sided"]:
        test = dict(metric="accuracy", left=(t["left"], t["budget"]), right=(t["right"], t["budget"]),
                    left_only=t["left_only"], right_only=t["right_only"])
        key = (test["metric"], test["left"], test["right"])
        seen.add(key)
        (primary if t["kind"] == "primary" else exploratory).append(test)
    for test in parse_pairwise(args.pairwise_txt):
        key = (test["metric"], test["left"], test["right"])
        if key in seen:
            continue                      # same test already counted
        if test["metric"] == "agreement" and "full" in (test["left"][0], test["right"][0]):
            continue                      # Full always agrees with itself: not a real test
        seen.add(key)
        exploratory.append(test)

    tests_out = {}
    for family, tests in (("primary", primary), ("exploratory", exploratory)):
        ps = [mcnemar(t["left_only"], t["right_only"]) for t in tests]
        adj = holm(ps)
        print(f"\n{family} family: {len(tests)} tests, Holm correction")
        print(f"{'metric':10s} {'left':14s} {'right':14s} {'L-only':>6s} {'R-only':>6s} {'p':>10s} {'Holm p':>10s}")
        for t, p, pa in sorted(zip(tests, ps, adj), key=lambda x: x[1]):
            flag = "  *" if pa < 0.05 else ""
            print(f"{t['metric']:10s} {fmt_run(t['left']):14s} {fmt_run(t['right']):14s} "
                  f"{t['left_only']:6d} {t['right_only']:6d} {p:10.3g} {pa:10.3g}{flag}")
        tests_out[family] = [dict(t, left=list(t["left"]), right=list(t["right"]), p=p, p_holm=pa)
                             for t, p, pa in zip(tests, ps, adj)]
    print("\n* = significant at 0.05 after Holm correction within its family")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(dict(intervals=ci_out, tests=tests_out), f, indent=2)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()