"""Run the frozen Llama FP8 LongBench sweep, resuming completed rows."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import threading
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
MODEL = "unsloth/Llama-3.2-3B-Instruct"
REVISION = "006f5dcd1393c3add266de40994ba96225e9689d"
METHODS = ("snapkv", "a_only", "b_only", "a_plus_b")
BUDGETS = (512, 1024, 256)


def progress_snapshot(out):
    # run_eval atomically replaces complete JSONL snapshots while writing.
    counts = {}
    for path in sorted(out.glob("*_test.jsonl")):
        counts[path.stem] = len(path.read_text(encoding="utf-8").splitlines())
    entry = dict(time=datetime.now().astimezone().isoformat(), rows_by_run=counts,
                 recorded=sum(counts.values()), expected=13 * 180)
    with (out / "progress.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(entry) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/llama_fp8")
    args = ap.parse_args()
    out = args.out.resolve()
    validation = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    assert len(validation["cases"]) == 2 and validation["budget_bytes"] == {
        "256": 28 * 2**20, "512": 56 * 2**20, "1024": 112 * 2**20,
    }
    common = ["--model", MODEL, "--revision", REVISION, "--device", "cuda",
              "--native-fp8", "--split", "test", "--prefill-chunk-size", "128",
              "--window", "64", "--budget-accounting", "exact"]
    full = out / "full_test.jsonl"
    runs = [("full", None, full)] + [
        (method, budget, out / f"{method}_b{budget}_test.jsonl")
        for budget in BUDGETS for method in METHODS
    ]
    timer = threading.Timer(3 * 60 * 60, progress_snapshot, args=(out,))
    timer.daemon = True
    timer.start()
    try:
        for method, budget, path in runs:
            extra = []
            if budget is not None:
                extra = ["--score-window", "instruction", "--budget", str(budget),
                         "--full-reference", str(full)]
                if method in ("a_only", "a_plus_b"):
                    extra += ["--alpha", "0.25"]
            print(f"Starting {path.name}", flush=True)
            with path.with_suffix(".log.txt").open("a", encoding="utf-8") as log:
                command = [sys.executable, "-u", str(ROOT / "scripts/run_eval.py"),
                           "--method", method, "--out", str(path), *common, *extra]
                subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)
            assert len(path.read_text(encoding="utf-8").splitlines()) == 180
            print(f"Verified {path.name}: 180 predictions", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/report_llama_fp8.py"),
                        "--out", str(out)], cwd=ROOT, check=True)
    finally:
        timer.cancel()
        progress_snapshot(out)


if __name__ == "__main__":
    main()
