"""Aggregate the Llama FP8 held-out sweep and compare with the frozen Qwen runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.report_stats import holm, mcnemar
from scripts.run_llama_fp8 import METHODS
from scripts.tune_report import paragraph

BUDGETS = (256, 512, 1024)
PAIRS = (("snapkv", "a_only"), ("a_only", "a_plus_b"), ("b_only", "a_plus_b"))
LABELS = dict(snapkv="SnapKV", a_only="A-only", b_only="B-only", a_plus_b="A+B")
COLORS = dict(snapkv="#176071", a_only="#a45139", b_only="#43805f", a_plus_b="#70548e")


def load_run(path, expected_ids):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    indexed = {r["id"]: r for r in rows}
    if len(rows) != len(indexed) or set(indexed) != expected_ids:
        raise ValueError(f"Incomplete or duplicate rows in {path}")
    return indexed


def summary(rows, method, budget):
    n = len(rows)
    correct = sum(r["correct"] for r in rows)
    agrees = sum(r["agrees_with_full"] for r in rows)
    return dict(method=method, budget=budget, n=n, correct=correct, accuracy=correct / n,
                agrees_with_full=agrees, agreement=agrees / n,
                mean_estimated_kv_bytes=mean(r["estimated_prefill_kv_bytes"] for r in rows),
                mean_full_kv_bytes=mean(r["full_kv_bytes"] for r in rows),
                mean_byte_ratio=mean(r["byte_ratio"] for r in rows),
                mean_resident_tensor_bytes=mean(r["prefill_kv_storage_bytes"] for r in rows))


def plot(out, metric, runs, full, qwen=None):
    fig, ax = plt.subplots(figsize=(8.6, 5.2), layout="constrained")
    ax.set_facecolor("#f2f5f2")
    ax.grid(axis="y", alpha=.25)
    for method in METHODS:
        ax.plot(BUDGETS, [runs[method, b][metric] for b in BUDGETS],
                "o-", color=COLORS[method], label=LABELS[method])
        if qwen:
            ax.plot(BUDGETS, [qwen[0][method, b][metric] for b in BUDGETS],
                    "s--", color=COLORS[method], alpha=.7)
    if metric == "accuracy":
        ax.axhline(full["accuracy"], color="#223238", linestyle=":", label="Llama FP8 Full KV")
        if qwen:
            ax.axhline(qwen[1]["accuracy"], color="#747f82", linestyle="-.", label="Qwen FP16 Full KV")
    title = "Accuracy" if metric == "accuracy" else "Agreement with each model's Full KV"
    if qwen:
        title += "\nLlama FP8 (solid circles) and Qwen FP16 (dashed squares)"
    else:
        title += " · Llama 3.2 3B FP8"
    ax.set(title=title, xlabel="FP16-equivalent KV pairs per head",
           ylabel="Accuracy" if metric == "accuracy" else "Full-KV agreement",
           xticks=BUDGETS, ylim=(0, 1.04))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right", ncol=2)
    name = ("cross_model_" if qwen else "llama_fp8_") + metric
    fig.savefig(out / (name + ".png"), dpi=190)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "results/llama_fp8")
    out = ap.parse_args().out
    ids = set(json.loads((ROOT / "data/splits.json").read_text(encoding="utf-8"))["test"])
    if len(ids) != 180:
        raise ValueError("Expected the frozen 180-example test set")
    full = load_run(out / "full_test.jsonl", ids)
    for row in full.values():
        if (row["pred"] != row["full_pred"] or not row["agrees_with_full"]
                or row["estimated_prefill_kv_bytes"] != row["full_kv_bytes"]):
            raise ValueError("Invalid Full KV row")
    baseline = summary(full.values(), "full", None)
    pairs, runs, results = {}, {}, {}
    for budget in BUDGETS:
        for method in METHODS:
            name = f"{method}_b{budget}_test.jsonl"
            rows = load_run(out / name, ids)
            for eid, row in rows.items():
                reference = full[eid]
                if (row["n_input_tokens"] != reference["n_input_tokens"]
                        or row["answer"] != reference["answer"]
                        or row["full_pred"] != reference["pred"]
                        or row["agrees_with_full"] != (paragraph(row["pred"]) == paragraph(reference["pred"]))
                        or row["estimated_prefill_kv_bytes"] > row["prefill_kv_byte_limit"]
                        or row["prefill_kv_byte_limit"] != budget * reference["full_kv_bytes"] // reference["n_input_tokens"]):
                    raise ValueError(f"Inconsistent pairing or budget: {name} {eid}")
            results[method, budget] = rows
            runs[method, budget] = summary(rows.values(), method, budget)
    for family, budgets in (("primary", (512, 1024)), ("supplementary", (256,))):
        tests = []
        for budget in budgets:
            for left, right in PAIRS:
                l, r = results[left, budget], results[right, budget]
                c = Counter((l[e]["correct"], r[e]["correct"]) for e in ids)
                b, d = c[True, False], c[False, True]
                tests.append(dict(budget=budget, left=left, right=right, left_only=b, right_only=d,
                                  p=mcnemar(b, d)))
        for row, adjusted in zip(tests, holm([r["p"] for r in tests])):
            row["p_holm"] = adjusted
        pairs[family] = tests
    qwen_source = json.loads((ROOT / "results/member_c_experiment_results.json").read_text(encoding="utf-8"))
    qwen_full = qwen_source["full_fp16"]["test"]
    qwen_runs = {(r["method"], r["budget"]): dict(r, agreement=r["agrees_with_full"] / r["n"])
                 for r in qwen_source["heldout"]["runs"]}
    if set(qwen_runs) != set(runs) or any(r["n"] != 180 for r in (*qwen_runs.values(), qwen_full)):
        raise ValueError("The frozen Qwen aggregate does not match the Llama run grid")
    (out / "summary.json").write_text(json.dumps(dict(full=baseline, runs=list(runs.values()),
        qwen_full=qwen_full, qwen_runs=list(qwen_runs.values()), mcnemar_exact_two_sided=pairs),
        indent=2) + "\n", encoding="utf-8")
    for metric in ("accuracy", "agreement"):
        plot(out, metric, runs, baseline)
        plot(out, metric, runs, baseline, (qwen_runs, qwen_full))

    lines = ["# LongBench PassageRetrieval-en · Llama 3.2 3B native FP8", "",
             "All runs used the original 180 held-out inputs and the frozen Qwen compression settings. "
             "Each agreement score uses its own model's Full-KV predictions.", "",
             "| Pairs/head | Method | Correct | Agreement | Logical KV (MiB) |",
             "|---:|---|---:|---:|---:|"]
    for row in (baseline, *runs.values()):
        b = row["budget"] or "Full"
        label = LABELS.get(row["method"], "Full KV")
        lines.append(f"| {b} | {label} | {row['correct']}/180 ({row['accuracy']:.1%}) | "
                     f"{row['agrees_with_full']}/180 ({row['agreement']:.1%}) | "
                     f"{row['mean_estimated_kv_bytes'] / 2**20:.2f} |")
    lines += ["", "## Paired exact McNemar tests", "",
              "| Family | Budget | Comparison | Left only | Right only | p | Holm p |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for family, tests in pairs.items():
        for t in tests:
            lines.append(f"| {family} | {t['budget']} | {LABELS[t['left']]} vs {LABELS[t['right']]} | "
                         f"{t['left_only']} | {t['right_only']} | {t['p']:.4g} | {t['p_holm']:.4g} |")
    lines += ["", "## Research questions", "",
              f"- **Full KV.** Llama {baseline['correct']}/180 ({baseline['accuracy']:.1%}), "
              f"Qwen {qwen_full['correct']}/180 ({qwen_full['accuracy']:.1%})."]
    for budget in BUDGETS:
        l = {m: runs[m, budget] for m in METHODS}
        q = {m: qwen_runs[m, budget] for m in METHODS}
        def delta(rows, left, right, key):
            return (rows[left][key] - rows[right][key]) * 100
        lines.append(f"- **{budget} pairs/head.** B-only minus SnapKV agreement: "
                     f"Llama {delta(l, 'b_only', 'snapkv', 'agreement'):+.1f} pp, "
                     f"Qwen {delta(q, 'b_only', 'snapkv', 'agreement'):+.1f} pp. "
                     f"A-only minus SnapKV accuracy: Llama {delta(l, 'a_only', 'snapkv', 'accuracy'):+.1f} pp, "
                     f"Qwen {delta(q, 'a_only', 'snapkv', 'accuracy'):+.1f} pp. "
                     f"A+B minus A-only / B-only accuracy: "
                     f"Llama {delta(l, 'a_plus_b', 'a_only', 'accuracy'):+.1f} / "
                     f"{delta(l, 'a_plus_b', 'b_only', 'accuracy'):+.1f} pp, Qwen "
                     f"{delta(q, 'a_plus_b', 'a_only', 'accuracy'):+.1f} / "
                     f"{delta(q, 'a_plus_b', 'b_only', 'accuracy'):+.1f} pp.")
    lines += ["", "## Implementation and limitations", "",
              "The loader streams original safetensors into a meta-initialized model, with E4M3FN "
              "decoder projection weights and dynamically scaled E4M3FN activations for native CUDA GEMM. "
              "Projection outputs, embeddings, output head, and the dense KV tensors use FP16. "
              "The compression planner and original answer parsing are reused. Agreement compares the parsed paragraph IDs.",
              "", "Model architecture, size, and weight precision vary simultaneously across the two models. "
              "The three budgets are equivalent per head, while absolute byte budgets differ by model. "
              "Eviction masks and fake quantization preserve dense backing storage. Logical byte savings "
              "and measured tensor storage are distinct, and the study does not establish GPU memory reduction or acceleration.",
              "", "## Reproduction", "",
              "Use the pinned safetensors checkpoint and a CUDA build of PyTorch with native FP8 CUDA support. "
              "The original test used PyTorch 2.5.1+cu121 and Transformers 4.55.2.",
              "", "```powershell",
              '$env:HF_HUB_OFFLINE = "1"',
              "python scripts/validate_llama_fp8.py --model unsloth/Llama-3.2-3B-Instruct "
              "--revision 006f5dcd1393c3add266de40994ba96225e9689d --out results/llama_fp8/validation.json",
              "python scripts/run_llama_fp8.py",
              "python scripts/report_llama_fp8.py",
              "```", ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
