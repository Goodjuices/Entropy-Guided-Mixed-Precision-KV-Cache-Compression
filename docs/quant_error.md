# Quantization error on real Qwen KV (Member D, Task 2 + optional Task 5)

**Question (proposal, open question):** how much INT4 error can Qwen2.5-1.5B's Keys tolerate, and should Keys be
grouped per channel (KIVI) rather than per token?

**Answer in short:** per-channel grouping is clearly right for Keys: it cuts INT4 error from about 9-10% to about
4% in the middle and last layers, and from 10% to 0.14% in layer 0, where a few channels hold huge outliers. Values
are fine per token (8-10% at INT4). Group size 64 saves 0.5 bit per number but raises the error by about 20%. INT2 is too
lossy (21-26% on Keys, 41-56% on Values). Grouping tokens that are far apart in position (what a tier holds after
eviction) raises Key INT4 error by only 7-15%.

## Setup

| | |
|---|---|
| Model | Qwen/Qwen2.5-1.5B-Instruct, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Prompt | PassageRetrieval-en row 77 (`a10166...e8`), the first ID of the **tuning** split; official LongBench prompt with chat template, no truncation, **12,327 tokens** |
| Cache | full prefill cache (no compression), post-RoPE Keys and Values, layers 0, 13 and 27, both KV heads |
| Quantizer | `kvcomp.quant.fake_quant` (asymmetric min-max, FP16 scale and zero point) over all 12,327 tokens of a head |
| Metric | relative error `‖x̂ − x‖ / ‖x‖` per head, averaged over the 2 KV heads |
| Run | `python scripts/quant_error.py --data data/passage_retrieval_en.jsonl --example 77 --layers 0 13 27 --bits 8 4 2 --group-sizes 32 64` |

Run on a laptop CPU in FP32 (the real runs use FP16 on a GPU). FP16 rounding of the cache is about 5e-4 relative,
far below the INT4 errors measured here, so this does not change the conclusions.

## 1. INT8 and INT4, group size 32 (the configuration we use)

| Layer | Tensor | INT8 per-token | INT8 per-channel | INT4 per-token | INT4 per-channel |
|---|---|---:|---:|---:|---:|
| 0 | K | 0.0059 | **0.0001** | 0.1023 | **0.0014** |
| 13 | K | 0.0052 | **0.0026** | 0.0882 | **0.0435** |
| 27 | K | 0.0054 | **0.0025** | 0.0925 | **0.0418** |
| 0 | V | **0.0058** | 0.0041 | **0.0988** | 0.0704 |
| 13 | V | **0.0053** | 0.0040 | **0.0904** | 0.0687 |
| 27 | V | **0.0048** | 0.0051 | **0.0811** | 0.0863 |

Bold = the grouping `kvcomp` uses (Keys per channel, Values per token).

- **Keys: per channel, as planned.** It halves INT4 error in layers 13 and 27 and removes almost all of it in layer 0.
- **Values: per token is acceptable.** Per channel would be 20-30% lower in layers 0 and 13 but higher in layer 27.
  Per-token Values is the KIVI design, and its groups never depend on which tokens a tier holds, so we keep it.
- **INT8 is essentially lossless** (≤ 0.6% everywhere). INT4 costs 4-10% relative error per tensor. Whether that
  hurts retrieval accuracy is decided end to end by the B-only and A+B runs, not by this table.

## 2. Outlier channels in the Keys

![max |K| per channel](key_channel_max.png)

| Layer | KV head | Top-5 channels by max \|K\| | Median channel max |
|---|---|---|---:|
| 0 | 0 | 63 (325.0), 62 (296.4), 61 (296.0), 124 (267.1), 127 (262.3) | 5.31 |
| 0 | 1 | 127 (263.0), 61 (262.9), 126 (262.4), 123 (251.5), 124 (249.7) | 5.00 |
| 13 | 0 | 116 (12.1), 124 (8.7), 57 (8.0), 100 (7.8), 67 (7.8) | 4.38 |
| 13 | 1 | 106 (12.1), 113 (10.7), 42 (10.4), 120 (10.1), 60 (9.9) | 5.50 |
| 27 | 0 | 114 (12.6), 55 (12.0), 53 (10.4), 108 (10.1), 123 (9.9) | 3.46 |
| 27 | 1 | 115 (14.1), 121 (10.8), 126 (10.2), 63 (10.2), 42 (9.2) | 4.32 |

- **Layer 0 has strong outlier channels:** channels about 50-63 and 115-127 reach 250-325, about 60x the median
  channel. These are the last dimensions of each RoPE half (channel i is rotated together with i + 64), i.e. the
  slowest-rotating frequencies. A per-token group of 32 channels that contains one of them gets a scale set by
  the outlier, which is why per-token INT4 error is 10% in layer 0 and per-channel only 0.14%.
- **Layers 13 and 27** have milder outliers (12-14, about 3x the median). Layer 27 shows the same rise toward
  channels 63 and 127.
- **No FP16 overflow risk:** the largest |K| or |V| in the cache is 325, far below FP16's 65,504, so scale and zero
  point always fit in FP16 (finding 2 of the byte-accounting review).

Note: in layer 0 the relative error is dominated by the large outlier channels, so the 0.14% mainly says that those
channels are reproduced well. The ranking of the two groupings is the same in every layer.

## 3. Tokens that are far apart in one per-channel group

With per-channel Keys, a group holds 32 consecutive tokens **of one tier**, which after eviction can be far apart in
the prompt. To test this, INT4 per-channel Key error is computed on the same number of tokens (12,327 / 8 = 1,540)
taken either as a contiguous block or as every 8th token.

| Layer | Adjacent tokens | Every 8th token | Change |
|---|---:|---:|---:|
| 0 | 0.0014 | 0.0015 | +7% |
| 13 | 0.0446 | 0.0513 | +15% |
| 27 | 0.0433 | 0.0476 | +10% |

Scattering raises the error by 7-15%: noticeable but small next to the 2x gain of per-channel over per-token
grouping. **Keeping per-channel Keys on scattered tier tokens is fine;** sorting tier tokens by position (what
`runner.apply_plan` already does) is enough.

## 4. Optional: group size 64 and INT2 (Task 5)

Bits per number include the FP16 scale and zero point (32 bits per group). Relative error, averaged over layers 13
and 27 (layer 0 Keys are dominated by outliers, see above):

| Precision | Group | Bits / number | Cost (FP16 = 1) | K per-channel | V per-token |
|---|---:|---:|---:|---:|---:|
| INT8 | 32 | 9.0 | 0.563 | 0.0026 | 0.0051 |
| INT8 | 64 | 8.5 | 0.531 | 0.0030 | 0.0061 |
| INT4 | 32 | 5.0 | 0.313 | 0.0427 | 0.0858 |
| INT4 | 64 | 4.5 | 0.281 | 0.0506 | 0.1036 |
| INT2 | 32 | 3.0 | 0.188 | 0.2150 | 0.4312 |
| INT2 | 64 | 2.5 | 0.156 | 0.2549 | 0.5188 |

- **Group size 64:** 10% cheaper INT4 (0.281 vs 0.313 of FP16) for 18-21% more error. A small trade either way;
  keeping 32 matches KIVI and the proposal.
- **INT2:** 40% cheaper than INT4, but Values get 41-56% relative error and Keys 21-26%. Not recommended as an
  extra tier; a Value that wrong carries little information, and evicting the token costs nothing.

Full per-layer numbers for every combination are printed by the command above.

## Limitations

- One prompt (12,327 tokens) and three layers. The patterns are consistent across layers 13 and 27 and match what
  KIVI reports for other models, but they are not averaged over prompts.
- The error is measured on all prompt tokens of a head, not on the exact token subsets a plan assigns to INT8 and
  INT4. Section 3 bounds how much the position spread of those subsets matters.
- Relative tensor error is a proxy. The effect on accuracy is measured by the end-to-end B-only and A+B runs.
