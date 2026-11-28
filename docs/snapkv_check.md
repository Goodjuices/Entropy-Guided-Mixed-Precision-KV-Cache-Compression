# Member B baseline checks

**November 24 update:** The missing C split and evaluation code have now been
integrated. C reports 200/200 full-cache successes and 7/20 tuning correctness
(35%). See [current Part B status](member_b_status.md) for attribution, evidence
limits, and the team handoff. The measurements and missing-file statements
below describe the original November 22 B audit.

This note covers full-cache inference, the project SnapKV baseline, and the
observation-window audit. No Member A/C/D source files were changed. The
optional `kvcomp/member_b_attention.py` and scripts/tests here belong to B.

## Reproduce

Use Python 3.12 and `requirements-member-b.txt` for the versions tested on this
Mac. On a CUDA machine, install the matching PyTorch wheel first. Generated
model files, data, predictions, and reference downloads remain ignored by Git.

```bash
python -m pip install -r requirements-member-b.txt
python -m pytest -q
python scripts/run_full_cache.py --inspect-only --out results/prompt_audit.jsonl
python scripts/run_full_cache.py --device mps --out results/full_cache.jsonl
```

The full runner downloads the model on first use. For a local cache inside this
checkout, set `HF_HOME=results/hf-cache`. On MPS, query-chunked attention is
selected automatically with 128 query rows per call. CUDA/CPU default to the
team's original attention. Use `--prefill-chunk-size 0` to reproduce the original
MPS behavior, or a positive value to opt into chunking on another device.

For the designated tuning gate, obtain C's fixed split file, then run:

```bash
python scripts/run_full_cache.py --splits data/splits.json --split tune \
  --out results/full_tune.jsonl
```

The script validates exactly 20 tuning and 180 test IDs, uniqueness, and full
coverage of the 200-example dataset. It does not silently create a split. The
30% gate is reported only when all 20 tuning examples succeeded. A partial run,
OOM, inspection-only run, or SnapKV run cannot pass this gate.

C's `eval/data.py`, `eval/prompt.py`, and `eval/metrics.py` are used automatically
when all three exist. `--adapter team` requires them. Until they exist, a local
fallback uses the exact official LongBench prompt and retrieval-score semantics.
It does not modify C's files. The script rejects altered/truncated prompts. It
reports both the official fractional score and binary correctness (score == 1),
which C's handover requests for McNemar testing.

Each JSONL record includes input length, prediction, score, correctness, TTFT,
decode time, status/OOM/error, and estimated retained prefill KV bytes. CUDA peak
allocated bytes are measured per example; MPS/CPU peak memory is explicitly
unavailable rather than fabricated. Estimated KV bytes are FP16-equivalent and
exclude weights, temporary attention allocations, and newly decoded tokens.

A run records model revision, package versions, input hash, split IDs, selected
IDs, configuration, and source hashes in a sibling `.meta.json`. Resume refuses
configuration/source/data changes. Successful records and failures are skipped;
`--retry-failures` retries only failures and the summary uses their latest result.
An interrupted partial JSON line is reported instead of silently discarded.

## Automated correctness evidence

The existing 27 tests passed before changes; **59 tests now pass**. New tests cover:

- Window scoring and head grouping against an independent causal-attention
  calculation on five inputs, and selected-position agreement with aligned
  kernel=1/no-sink settings.
- Full-cache multi-token output against Hugging Face SDPA generation, and
  unlimited-budget SnapKV identity.
- Alpha=0 plus FP16-only allocation identity with SnapKV.
- Original positions 80, 81, 82 after an 80-token prefill, despite eviction.
- Evicted values cannot affect decode; new tokens remain visible in every head.
- Protected-window/sink overlap, short prompts, and state reset after failure.
- Query-chunked prefill vs unchunked causal attention with boolean/additive/no
  input masks; full/unlimited/compressed generation agreement on a tiny model.
- Runner split validation, fractional metric behavior, resume fingerprints,
  per-example OOM continuation, failure retry, and incomplete tuning gates.

Tiny random models establish implementation correctness, not retrieval quality.
They do not establish bitwise equality across different hardware or kernels.

## Reference implementation comparison

Sources inspected on November 22, 2026:

- [NVIDIA kvpress SnapKVPress](https://github.com/NVIDIA/kvpress/blob/main/kvpress/presses/snapkv_press.py)
- [Original SnapKV implementation](https://github.com/FasterDecoding/SnapKV/blob/main/snapkv/monkeypatch/snapkv_utils.py)
- [LongBench prompt](https://github.com/THUDM/LongBench/blob/main/LongBench/config/dataset2prompt.json)
- [LongBench retrieval metric](https://github.com/THUDM/LongBench/blob/main/LongBench/metrics.py)

The downloaded NVIDIA source SHA-256 is
`5bfd86c3097a55c7154144b71a1962e1881c2da6488a9ddaab949da4144f8705`.
`check_snapkv.py` executes its `score` method verbatim with supplied window
attention probabilities. It does not install the full kvpress package or claim
to compare complete generation pipelines. Scoring is compared in FP32 to
isolate algorithm differences; reduced-precision rounding remains a separate
possible source of differences.

```bash
curl -L --fail https://raw.githubusercontent.com/NVIDIA/kvpress/main/kvpress/presses/snapkv_press.py \
  -o results/snapkv_press.py
python scripts/check_snapkv.py --reference-source results/snapkv_press.py \
  --synthetic --examples 5 --out results/snapkv_synthetic.json
python scripts/check_snapkv.py --reference-source results/snapkv_press.py \
  --device mps --examples 3 --out results/snapkv_real.json
```

The real audit uses the first three dataset records for a structural comparison,
without using answers to choose hyperparameters. It captures layer-zero post-RoPE
Q/K and stops after that layer. `window=64` and `budget=512` are audit settings,
not a tuned production choice. The JSON stores all selected positions per head.

Five synthetic comparisons passed aligned score and exact selected-position
checks. Native default selections overlapped in 458–472 of 512 positions per
head on these synthetic inputs. These differences are expected because the
configurations below differ.

| Detail | Project baseline | NVIDIA kvpress |
| --- | --- | --- |
| Window aggregation | Sum | Mean; same ranking up to a positive factor |
| Pool | Max, kernel 7 | Average, kernel 5 |
| GQA combination | Average query-head scores before pooling | Pool each query head, then average |
| Protected tokens | First 4 sinks and final window | Final window; no explicit first-4 protection in SnapKVPress |
| Budget | FP16 pairs/head including protected tokens | Retained positions from compression ratio |
| Pool domain | Whole prompt, sliced afterward | Historical prefix only, excluding window |
| Storage | Full cache plus masks | Physically pruned cache |
| Score arithmetic | FP32 logits/probabilities | Model-dtype logits; softmax cast back to model dtype |

Averaging commutes with average pooling, but not with max pooling. Merely setting
both implementations to kernel 7 does not establish identical selection. Max
pooling also creates tied plateaus; `topk` vs `argsort` may select different but
equally scored positions at a cutoff.

### Real first-layer comparison

The three real prompts completed the audit using Qwen revision
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. With kernel=1 and no protected sinks,
**all 512 selected positions agreed in both KV heads for all three prompts**.
FP32 scores were not numerically identical: maximum absolute differences were
1.39e-6, 2.36e-6, and 2.12e-6, respectively. They did not pass the strict
`rtol=1e-4, atol=1e-7` score comparison; the report preserves this fact rather
than relaxing tolerances. They did not change aligned top-k selections here.

With each implementation's native pooling/sink choices, overlaps were:

| Dataset row | KV head 0 | KV head 1 |
| --- | ---: | ---: |
| 1 | 416 / 512 | 386 / 512 |
| 2 | 411 / 512 | 416 / 512 |
| 3 | 405 / 512 | 378 / 512 |

This supports describing the project's baseline as a **SnapKV variant**, not an
exact reproduction of NVIDIA's default configuration. Full answer equivalence
against the kvpress generation pipeline has not been tested.

### Finding for Member A: pooling across the protected window

`planner.build_plan` pools the entire raw score vector before slicing candidates.
An observation-window peak can therefore raise scores of the last three
historical positions with kernel 7. The original SnapKV implementation and
kvpress remove the observation-window scores before pooling. The new regression
fixture demonstrates that current project selection can favor a historical
position with zero historical pooled importance solely because its protected
neighbor has a high score.

This remains an explicit baseline deviation, not a claimed reference match.
A should decide whether to pool only the historical prefix before slicing sinks,
or keep and disclose this project-specific variant. The handover assigns this
file to A, so B has not silently changed its semantics. No message has been sent
to the group on the user's behalf.

## Real prompt inspection

The official 200-example dataset was tokenized with Qwen2.5-1.5B-Instruct's chat
template, without truncation. Input lengths: **10,412 minimum, 12,944.12 mean,
15,670 maximum**. All fit below 32,768 with a 32-token answer allowance.

For the first three examples, exactly **41 tokens follow the abstract**. These
are the final answer-format instruction and the chat-template suffix.

| Dataset row | Input tokens | Abstract tokens | Covered by last 32 | Last 64 | Last 128 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 11,471 | 73 | 0 | 23 | 73 |
| 2 | 11,912 | 142 | 0 | 23 | 87 |
| 3 | 13,335 | 156 | 0 | 23 | 87 |

Thus w=32 misses the abstract in all three inspected prompts. w=64 and w=128
include part of it, but w=128 does not always cover it completely. This is a
prompt-structure finding, not evidence that one window has better accuracy.
A must choose the window using the designated tuning set only.

The decoded suffix begins:

```text
 abstract is from. The answer format must be like "Paragraph 1", "Paragraph 2", etc.

The answer is: <|im_end|>
<|im_start|>assistant
```

## Mac feasibility and outstanding experiment requirements

The original unchunked MPS path failed on the first 11,471-token example with
an out-of-memory error: 16.81 GB allocated against an 18.13 GB allocator limit.
The model weights were loaded; the failure was during inference. The B-owned
query-chunked implementation bounds temporary attention rows while preserving
the complete causal history, cache, and original positions. It does not lower
precision, truncate the prompt, or disable MPS memory safeguards.

C's canonical split manifest and evaluation files were absent at the inspected
repository revision `a279ef32a4f71b0cc2fa438fef102c1132b4f258`. A 20-example tuning
accuracy cannot be honestly reported until that manifest is supplied. The full
200-example inference gate must be supported by actual successful run records,
not by tokenization or tiny-model tests.

The bounded-memory full-cache pilot succeeded on that same 11,471-token input:
71.21 s TTFT, 12.27 s decode, 94.66 s total including model loading. It generated
`Paragraph 14` for reference `Paragraph 15` (incorrect). This is one feasibility
example, not tuning accuracy. Its estimated FP16 prefill cache is 328,896,512
bytes; actual MPS peak allocated memory was not measured.

At this speed, all 200 examples would take several hours on the Mac; token
lengths and throughput vary, so this is only an estimate. The full 200-example
run has **not** been completed. Keep its status separate from the successful
200-prompt tokenization audit and the three-prompt first-layer reference audit.

The real SnapKV pilot also completed without truncation or OOM at window=64,
budget=512: 74.50 s TTFT, 3.36 s decode, 85.24 s total. It retained 512 FP16 pairs per head, using 28672/28672 budget units (4.46% of full prefill KV bytes). Its answer was `Paragraph 1` (incorrect for this example).
These are feasibility checks, not final benchmark results.

## Update (Member A, Nov 27, 2026)

The planner now max-pools only inside the candidate range `[n_sink, N - w)`, as reference SnapKV does.
Protected sinks and observation-window tokens no longer raise the scores of neighbouring candidates.
`tests/test_snapkv.py::test_observation_window_does_not_leak_into_candidates` checks this.
All earlier tuning numbers (C's reports) were produced before this change and must be re-run.