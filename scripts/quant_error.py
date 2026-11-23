"""Task 2: relative quantization error on real Qwen KV, plus max |K| per channel (outlier channels).

Usage (Colab / laptop GPU):
    python scripts/quant_error.py --data data/passage_retrieval_en.jsonl --example 0 --layers 0 13 27
    python scripts/quant_error.py --prompt-file prompt.txt --layers 0 13 27
    python scripts/quant_error.py --synthetic            # no model: checks that the script itself runs

Prints a markdown table (paste into docs/quant_error.md) and saves docs/key_channel_max.png.
"Adjacent" groups contiguous tokens; "scattered" takes every k-th token, mimicking a tier whose tokens are far
apart in position (what per-channel grouping sees after eviction): it quantizes the subset as one matrix.
"""
import argparse
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from kvcomp.quant import fake_quant

def rel_err(x, y):
    return ((y.float() - x.float()).norm() / x.float().norm()).item()


def prompt_ids(tok, a):
    """Real LongBench example via B's prompt builder (chat template, no truncation), or a raw text file."""
    if a.data:
        from run_full_cache import build_input_ids, load_examples   # scripts/ is on sys.path
        ex = load_examples(a.data)[a.example]
        print(f"example {a.example}: _id={ex['_id']}, answer={ex['answers']}")
        ids = build_input_ids(tok, ex)
        return ids["input_ids"] if not torch.is_tensor(ids) else ids
    text = open(a.prompt_file, encoding="utf-8").read()
    return tok(text, return_tensors="pt").input_ids[:, :a.max_tokens]


def load_kv(model_name, a):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16).cuda().eval()
    ids = prompt_ids(tok, a).cuda()
    with torch.no_grad():
        out = model(ids, use_cache=True, logits_to_keep=1)   # last-position logits only (R4)
    cache = out.past_key_values
    if hasattr(cache, "layers"):                              # newer transformers
        return [(l.keys[0].float().cpu(), l.values[0].float().cpu()) for l in cache.layers], ids.shape[1]
    return [(cache[i][0][0].float().cpu(), cache[i][1][0].float().cpu()) for i in range(len(cache))], ids.shape[1]


def synthetic_kv(n_layers=4, n_tokens=1000, heads=2, d=128):
    g = torch.Generator().manual_seed(0)
    kv = []
    for _ in range(n_layers):
        k = torch.randn(heads, n_tokens, d, generator=g)
        k[:, :, :4] *= 30                                    # fake outlier channels
        kv.append((k, torch.randn(heads, n_tokens, d, generator=g)))
    return kv, n_tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--data", help="LongBench jsonl, e.g. data/passage_retrieval_en.jsonl (preferred)")
    ap.add_argument("--example", type=int, default=0, help="row index in --data")
    ap.add_argument("--prompt-file", help="raw text instead of --data (no chat template)")
    ap.add_argument("--max-tokens", type=int, default=10000, help="truncation, --prompt-file only")
    ap.add_argument("--layers", type=int, nargs="*", default=[0, 13, 27])
    ap.add_argument("--stride", type=int, default=8, help="k for the scattered-token experiment")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out-png", default="docs/key_channel_max.png")
    a = ap.parse_args()

    if not a.synthetic and not (a.data or a.prompt_file):
        ap.error("give --data, --prompt-file or --synthetic")
    kv, n = synthetic_kv() if a.synthetic else load_kv(a.model, a)
    layers = [l for l in a.layers if l < len(kv)] or [0]
    print(f"prompt tokens: {n}; layers: {layers}\n")
    print("| layer | tensor | bits | grouping | rel. error (mean over heads) |")
    print("|---|---|---|---|---|")
    for li in layers:
        K, V = kv[li]
        for name, T in (("K", K), ("V", V)):
            for bits in (8, 4):
                for axis in ("token", "channel"):
                    e = sum(rel_err(T[h], fake_quant(T[h], bits, 32, axis)) for h in range(T.shape[0])) / T.shape[0]
                    print(f"| {li} | {name} | INT{bits} | per-{axis} | {e:.4f} |")

    print(f"\nKeys, per-channel INT4: adjacent tokens vs every {a.stride}-th token (same number of tokens)")
    print("| layer | adjacent | scattered |")
    print("|---|---|---|")
    for li in layers:
        K = kv[li][0]
        m = K.shape[1] // a.stride
        ea = sum(rel_err(K[h, :m], fake_quant(K[h, :m], 4, 32, "channel")) for h in range(K.shape[0])) / K.shape[0]
        sub = [K[h, ::a.stride][:m] for h in range(K.shape[0])]
        es = sum(rel_err(s, fake_quant(s, 4, 32, "channel")) for s in sub) / len(sub)
        print(f"| {li} | {ea:.4f} | {es:.4f} |")

    fig, axs = plt.subplots(1, len(layers), figsize=(4 * len(layers), 3), squeeze=False)
    for ax, li in zip(axs[0], layers):
        mx = kv[li][0].abs().amax(dim=1)                      # [heads, d]
        for h in range(mx.shape[0]):
            ax.plot(mx[h].numpy(), lw=0.8, label=f"KV head {h}")
        ax.set_title(f"layer {li}: max |K| per channel"); ax.set_xlabel("channel"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(a.out_png, dpi=150)
    print(f"\nsaved {a.out_png}")


if __name__ == "__main__":
    main()
