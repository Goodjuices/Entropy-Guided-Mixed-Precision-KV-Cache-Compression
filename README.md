# Entropy-Guided Mixed-Precision KV Cache Compression

ELEC / COMP 576 final project. Training-free KV cache compression for
Qwen2.5-1.5B-Instruct and Llama 3.2-3B-Instruct on LongBench PassageRetrieval-en.
See the [native FP8 Llama experiment](docs/member_c_llama_fp8_results.md) for the extension and results.

- **A – entropy budgets:** split the cache budget across the model's KV heads in proportion to `exp(alpha * H)`, where `H` is each head's attention entropy.
- **B – precision tiers:** inside each head, keep top-ranked tokens in FP16, the next in INT8, the next in INT4, evict the rest.

The five compared methods are presets of one code path:

| Preset | alpha | shares FP16/INT8/INT4 | Meaning |
| --- | --- | --- | --- |
| `full` | – | – | full FP16 cache |
| `snapkv` | 0 | 1 / 0 / 0 | equal budgets, FP16 eviction |
| `a_only` | 0.5 | 1 / 0 / 0 | entropy budgets, FP16 eviction |
| `b_only` | 0 | 0.5 / 0.25 / 0.25 | equal budgets, mixed precision |
| `a_plus_b` | 0.5 | 0.5 / 0.25 / 0.25 | both |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                        # on the RTX 3060 laptop install the CUDA build of torch first
pytest -q                                              # all tests should pass (the torch tests use a tiny random model)
python scripts/smoke_test.py --tokens 4000 --budget 128 --examples 5
```

The device is chosen automatically (CUDA > Apple MPS > CPU). The first run downloads the model (~3 GB).

## Using the library

```python
from kvcomp import load_model, make_config, generate

model, tok = load_model("Qwen/Qwen2.5-1.5B-Instruct")
ids = tok.apply_chat_template([{"role": "user", "content": prompt}],
                              add_generation_prompt=True, return_tensors="pt")
text, stats = generate(model, tok, ids, make_config("a_plus_b", budget_per_head=512), max_new_tokens=32)
# stats: byte_ratio, used_units, budget_units, kept_tokens_per_head, tier_tokens, entropy, head_budget_units, ttft_s, ...
```

Budgets are in **FP16-pair units**: 1 unit = one token's Key + Value for one KV head in FP16.
`budget_per_head=512` means the whole model may use `28 layers x 2 heads x 512` units, sinks and observation window included.

## How it works

1. **Prefill** the whole prompt once. The custom attention function (`kvcomp/attention.py`, registered as `attn_implementation="kvcomp"`) also computes, in every layer, the attention the last `w` prompt Queries give to each earlier token (`scoring.window_scores`).
2. **Plan** (`planner.build_plan`): entropy of the raw scores per head -> head budgets (`budget.allocate_budgets`) -> tier sizes (`tiers.tier_counts`) -> ranking by max-pooled scores -> a precision map per layer, `[H_kv, N]` with values 16 / 8 / 4 / 0.
3. **Apply** (`runner.apply_plan`): INT8 / INT4 tokens are replaced by their quantize-dequantize values in the cache; evicted tokens are hidden by a per-head attention mask during decoding. Nothing is removed, so RoPE positions stay correct.
4. **Decode** greedily; new tokens are stored in FP16.

Memory is reported from the byte model (`kvcomp/bytes.py`), not measured: the simulation does not store real low-bit tensors.

## Layout and owners

```
kvcomp/
  config.py      A   CompressConfig + the five presets
  scoring.py     A   observation-window scores, pooling, entropy   (used by B's SnapKV checks)
  budget.py      A   entropy / equal budget allocation             (numpy only)
  tiers.py       A   FP16 / INT8 / INT4 counts per head            (pure Python)
  planner.py     A   scores -> precision map + stats
  attention.py   A   custom attention: capture scores, per-head masks
  runner.py      A   load_model, apply_plan, generate
  quant.py       D   fake quantization (initial version by A)
  bytes.py       D   byte cost model (initial version by A)
eval/            C   data loading, prompts, splits, scoring, McNemar   (to be added)
scripts/
  smoke_test.py  A   synthetic sanity check of all methods
  run_eval.py    C   main experiment runner                            (to be added)
tests/               pytest; every member adds tests for their own files
docs/                handover notes for members B, C, D
data/, results/      not tracked by git
```

## Git rules

- Work on your own branch (`member-b`, `member-c`, ...), open a pull request to `main`.
- Run `pytest -q` before every merge. Never commit data, model files or results.
- Do not change another member's files without telling them; if you need a new function from someone, ask in the group chat.