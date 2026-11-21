# Handover – Member D: quantization, protected tokens, byte accounting

Proposal stage: **4**.

## What already exists (written by A so the pipeline could run end to end – please review it, you own it now)

- `kvcomp/quant.py` – `fake_quant(x, bits, group_size, axis)`: asymmetric min-max quantize-dequantize of a `[n_tokens, head_dim]` matrix. `axis="token"` (groups of 32 channels per token, used for Values) or `axis="channel"` (groups of 32 tokens per channel, KIVI-style, used for Keys). Scale and zero point are rounded to FP16.
- `kvcomp/bytes.py` – cost model: FP16 = 16 bits, INT8 = 8 + 32/32 = 9 bits, INT4 = 5 bits per number (FP16 scale + zero point per group of 32).
- `runner.apply_plan` calls `fake_quant` for the INT8 / INT4 tokens of every head; `planner.build_plan` reports `used_units`, `budget_units`, `byte_ratio`.

Keep the function names and arguments of `fake_quant`, `cost_units` and `pair_bytes`; tell A before changing them.

## Tasks

1. **Check `fake_quant`.** Add tests: outputs stay within each group's [min, max]; a constant group comes back unchanged; INT8 error < INT4 error; the `channel` axis works when the number of tokens is not a multiple of 32.
   *Done when:* `tests/test_quant.py` passes.
2. **Measure the error on real Qwen KV.** Run one prefill of a real prompt (full cache), take the Keys and Values of a few layers, and report the relative error `||x_hat - x|| / ||x||` for INT8 and INT4 with per-token and per-channel grouping. Also plot the max absolute value per channel of the Keys to see outlier channels.
   *Done when:* a small table and the plot are in `docs/quant_error.md`. This answers the proposal's open question "how much INT4 error can Qwen's Keys tolerate" and confirms (or not) per-channel Keys.
3. **Byte accounting.** Check that `cost_units(8) = 9/16` and `cost_units(4) = 5/16` match what we would really store, that the proposal example gives 128 + 113 + 204 tokens, and that `stats["used_units"] <= stats["budget_units"]` for all presets on real prompts at budgets 512 and 1,024.
   *Done when:* `tests/test_bytes.py` passes and you have posted the `byte_ratio` of each method on one real prompt.
4. **Protected tokens.** Check that the 4 sinks and the observation window are always FP16 in the precision map, also for very short prompts (`N <= window + 4`).
   *Done when:* covered by a test.
5. *(optional)* Try group size 64 and an INT2 tier, and report the error and byte cost.

Note: with per-channel Keys, the tokens grouped together are the INT4 (or INT8) tokens of one head in position order, so one group may span tokens that are far apart. Say in `docs/quant_error.md` whether this makes the error noticeably larger than grouping neighbouring tokens.

## Files you own

`kvcomp/quant.py`, `kvcomp/bytes.py`, `tests/test_quant.py`, `tests/test_bytes.py`, `docs/quant_error.md`.