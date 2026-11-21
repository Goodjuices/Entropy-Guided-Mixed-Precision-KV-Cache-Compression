# Handover – Member B: full-cache inference and SnapKV baseline

Proposal stages: **1** (with C) and **3**.

## What already exists

- `make_config("full")` runs the full FP16 cache; `make_config("snapkv")` is the SnapKV baseline (equal budgets, FP16 eviction). Both go through `kvcomp.generate`.
- SnapKV scoring is in `kvcomp/scoring.py` (`window_scores`, `pool_scores`); selection is in `kvcomp/planner.py`.
- `tests/test_torch_parts.py` already checks that our attention equals HuggingFace SDPA and that an unlimited budget reproduces the full cache.

Start with:

```bash
pip install -r requirements.txt
pytest -q
python scripts/smoke_test.py --tokens 4000 --budget 128 --examples 5 --methods full snapkv
```

## Tasks

1. **Full-cache run on all 200 examples** (use C's loader and prompt from `eval/` once ready; until then use the smoke test).
   For every example record: input tokens, peak memory (`torch.cuda.max_memory_allocated()` on CUDA), `ttft_s`, and whether it ran out of memory.
   *Done when:* all 200 inputs run without truncation or out-of-memory errors, or you have a list of the ones that fail and why.
2. **Gate check:** full-cache accuracy on the 20 tuning examples.
   *Done when:* the number is posted in the group chat. If it is below about 30%, tell everyone at once: we then move to Qwen2.5-3B-Instruct on a shared GPU.
3. **Check our SnapKV against a reference implementation** (KVCache-Factory or NVIDIA kvpress).
   On 3–5 examples compare the selected token positions of one layer, or at least the answers. List every difference you find (pooling type, kernel size, how query heads are combined, whether the window counts toward the budget).
   *Done when:* the differences are written in `docs/snapkv_check.md` and either fixed (with A) or explained.
4. **Look at the observation window.** For 3 real prompts, decode and print the last 32, 64 and 128 tokens.
   *Done when:* you tell A how many of the final tokens are instruction / chat template and where the abstract starts. A uses this to choose `w`.

## Files you own

- `scripts/run_full_cache.py` (new): task 1 and 2.
- `tests/test_snapkv.py` (new): any extra checks for task 3.
- `docs/snapkv_check.md` (new).

Do not change `scoring.py` or `planner.py` yourself; if you find a bug, open an issue or tell A.