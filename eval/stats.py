"""Report fixed-split accuracy and two-sided exact McNemar comparisons."""
import argparse
import json
from pathlib import Path

from scipy.stats import binomtest


PAIRS = (("snapkv", "a_only"), ("b_only", "a_plus_b"), ("a_only", "a_plus_b"))
METHODS = ("full", "snapkv", "a_only", "b_only", "a_plus_b")
ROOT = Path(__file__).resolve().parents[1]


def mcnemar(left, right):
    """Inputs map the same example IDs to binary outcomes."""
    if not left or left.keys() != right.keys():
        raise ValueError("McNemar requires identical nonempty ID sets")
    left_only = sum(left[i] and not right[i] for i in left)
    right_only = sum(right[i] and not left[i] for i in left)
    discordant = left_only + right_only
    p = binomtest(left_only, discordant, p=0.5).pvalue if discordant else 1.0
    return left_only, right_only, p


def read_run(path, expected_ids):
    meta_path = path.with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    config = meta.get("config", {})
    outcomes = {}
    group = None
    run_id = None
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            eid, method = row["id"], row["method"]
            if row.get("status", "ok") != "ok":
                raise ValueError(f"{path.name} contains an unsuccessful record for {eid}")
            if eid in outcomes or type(row.get("correct")) is not bool:
                raise ValueError(f"Duplicate ID or invalid binary outcome: {eid}")
            if row["correct"] != (row["score"] == 1.0):
                raise ValueError(f"Inconsistent binary score for {eid}")
            budget = None if method == "full" else row.get("budget", config.get("budget_per_head"))
            if method not in METHODS or (method != "full" and not isinstance(budget, int)):
                raise ValueError(f"Invalid method or budget in {path.name}")
            key = (method, budget)
            if group is not None and (group != key or run_id != row.get("run_id")):
                raise ValueError(f"Multiple runs in {path.name}")
            group, run_id = key, row.get("run_id")
            outcomes[eid] = row["correct"]
    if set(outcomes) != set(expected_ids):
        raise ValueError(f"{path.name} must cover every selected split ID exactly once")
    return group, outcomes, meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs="+")
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits.json")
    parser.add_argument("--split", choices=("tune", "test"), default="test")
    args = parser.parse_args(argv)
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    all_ids = splits["tune"] + splits["test"]
    if len(splits["tune"]) != 20 or len(splits["test"]) != 180 or len(set(all_ids)) != 200:
        raise ValueError("Invalid 20/180 split manifest")
    runs = {}
    protocol = None
    for path in args.files:
        key, outcomes, meta = read_run(path, splits[args.split])
        if key in runs:
            raise ValueError(f"Duplicate result group {key}")
        if meta:
            settings = tuple(meta.get(k) for k in (
                "data_sha256", "model", "revision", "dtype", "max_new_tokens",
                "torch", "transformers", "device", "prefill_chunk_size",
            ))
            if protocol is not None and settings != protocol:
                raise ValueError("Input files use different data, models or inference settings")
            protocol = settings
        runs[key] = outcomes

    print("method\tbudget\tcorrect/total\taccuracy")
    for (method, budget), outcomes in runs.items():
        n, correct = len(outcomes), sum(outcomes.values())
        print(f"{method}\t{budget if budget is not None else 'full'}\t{correct}/{n}\t{correct/n:.2%}")
    print("budget\tleft\tright\tleft_only\tright_only\tp_exact")
    budgets = sorted({budget for _, budget in runs if budget is not None})
    for budget in budgets:
        for left, right in PAIRS:
            if (left, budget) in runs and (right, budget) in runs:
                a, b, p = mcnemar(runs[left, budget], runs[right, budget])
                print(f"{budget}\t{left}\t{right}\t{a}\t{b}\t{p:.8g}")


if __name__ == "__main__":
    main()
