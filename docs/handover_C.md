# Handover – Member C: data, splits, evaluation and statistics

Proposal stages: **1** (with B) and **2**.

## What already exists

The model side is ready: `kvcomp.generate(model, tok, input_ids, cfg, max_new_tokens)` returns `(text, stats)` for one prompt. You build everything around it.

## Tasks

1. **Data.** Download LongBench `passage_retrieval_en.jsonl` (official LongBench release, `data.zip`) into `data/`. Each line has `input` (the abstract), `context` (30 paragraphs), `answers` (e.g. `["Paragraph 7"]`), `_id`.
   *Done when:* `eval/data.py` has `load_examples(path) -> list[dict]` and returns 200 examples.
2. **Prompt.** Copy the `passage_retrieval_en` template exactly from the official `config/dataset2prompt.json`, and the answer length from `dataset2maxlen.json`. Wrap it with `tok.apply_chat_template([...], add_generation_prompt=True, return_tensors="pt")`. **No truncation.**
   *Done when:* `eval/prompt.py` has `build_input_ids(tok, example)` and you have posted the min / mean / max token length of all 200 prompts.
3. **Fixed splits.** With seed 576, pick 20 tuning ids (the first 10 are also the format-check set) and 180 test ids.
   *Done when:* `data/splits.json` = `{"tune": [...], "test": [...]}` is committed (it is the only data file in git).
4. **Scoring.** Use LongBench's official `retrieval_score` (from its `metrics.py`, cite it in a comment). Count an answer as correct when the score is 1.0.
   *Done when:* the parser agrees with your manual check on the 10 format-check outputs.
5. **Experiment runner** `scripts/run_eval.py`:
   ```
   python scripts/run_eval.py --method a_plus_b --budget 512 --alpha 0.5 --window 64 --split test --out results/a_plus_b_b512_test.jsonl
   ```
   Write one JSON line per example and skip ids already in the output file (so a crashed run can resume):
   ```
   {"id", "method", "budget", "alpha", "window", "pred", "answer", "score", "correct",
    "n_input_tokens", "byte_ratio", "kept_tokens_per_head", "ttft_s"}
   ```
   Build the config with `make_config(method, budget_per_head=..., alpha=..., window=...)`; do not pass `alpha` for `full`.
6. **Statistics** `eval/stats.py`: read result files, print an accuracy table (method x budget), and run McNemar's exact test between pairs of methods on the same ids (`scipy.stats.binomtest` on the discordant pairs).
   *Done when:* it prints the table and p-values for (snapkv vs a_only), (b_only vs a_plus_b), (a_only vs a_plus_b).

## Files you own

`eval/data.py`, `eval/prompt.py`, `eval/metrics.py`, `eval/stats.py`, `scripts/run_eval.py`, `data/splits.json`, `tests/test_eval.py`.
Add `scipy` to `requirements.txt` when you need it.