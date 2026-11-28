# Member C experiment results

The [fixed split](../data/splits.json) contains 20 tuning examples and 180 held-out examples. The runs use commit 7a649b8, which includes the candidate-only pooling fix 8f4b040. Full FP16 scored 7/20 on tuning and 56/180 on the held-out split.

## D1–D3 tuning

The [tuning protocol](tuning_protocol.md) makes decisions on the 20 tuning examples. Agreement with Full counts matching paragraph numbers, including cases where both predictions are wrong.

| Step | Decision | Evidence |
|---|---|---|
| D1 | Score with the 31 instruction tokens | 29/80 correct vs 21/80 with the final 64 tokens. |
| D2 | Set alpha to 0.25 for A-only and A+B | Tied 0.5 at 15/40 correct and agreed with Full more often (30/40 vs 18/40). |
| D3 | Keep 512 and 1,024 for the primary comparison | At 1,024 every method answered at least two questions differently from Full. |

| Step | Method | Budget | Scoring | Alpha | Correct | Agrees with Full |
|---|---|---:|---|---:|---:|---:|
| D1 | SnapKV | 512 | tail | 0 | 5/20 | 4/20 |
| D1 | SnapKV | 512 | instruction | 0 | 7/20 | 16/20 |
| D1 | A-only | 512 | tail | 0.5 | 4/20 | 5/20 |
| D1 | A-only | 512 | instruction | 0.5 | 6/20 | 5/20 |
| D1 | B-only | 512 | tail | 0 | 6/20 | 15/20 |
| D1 | B-only | 512 | instruction | 0 | 7/20 | 18/20 |
| D1 | A+B | 512 | tail | 0.5 | 6/20 | 7/20 |
| D1 | A+B | 512 | instruction | 0.5 | 9/20 | 13/20 |
| D2 | A-only | 512 | instruction | 0.25 | 8/20 | 12/20 |
| D2 | A-only | 512 | instruction | 1 | 1/20 | 3/20 |
| D2 | A+B | 512 | instruction | 0.25 | 7/20 | 18/20 |
| D2 | A+B | 512 | instruction | 1 | 0/20 | 3/20 |
| D3 | SnapKV | 256 | instruction | 0 | 5/20 | 4/20 |
| D3 | A-only | 256 | instruction | 0.25 | 1/20 | 2/20 |
| D3 | B-only | 256 | instruction | 0 | 9/20 | 17/20 |
| D3 | A+B | 256 | instruction | 0.25 | 7/20 | 6/20 |
| D3 | SnapKV | 1,024 | instruction | 0 | 7/20 | 18/20 |
| D3 | A-only | 1,024 | instruction | 0.25 | 7/20 | 18/20 |
| D3 | B-only | 1,024 | instruction | 0 | 7/20 | 18/20 |
| D3 | A+B | 1,024 | instruction | 0.25 | 6/20 | 17/20 |

D2 reused two D1 instruction runs with alpha 0.5. The table covers all 400 new tuning predictions.

## Results on the 180 held-out examples

All compressed methods use Qwen2.5-1.5B-Instruct, the 31 instruction tokens for scoring, four protected prefix tokens and 64 protected suffix tokens. A-only and A+B use alpha 0.25. The mixed-precision methods allocate bytes in a 50%/25%/25% split for FP16/INT8/INT4, with groups of 32. Exact byte accounting includes metadata for incomplete Key groups.

The **primary runs** use 512 and 1,024. The **256 run is supplementary** and was requested after the primary runs. All 2,160 compressed predictions passed the sample ID, scoring, and byte-cap checks.

| Budget | Method | Correct | Agrees with Full | Mean packed KV estimate |
|---|---|---:|---:|---:|
| Full cache | Full FP16 | 56/180 (31.11%) | — | 354.961 MiB |
| 256 (supplementary) | SnapKV | 42/180 (23.33%) | 50/180 | 7.000 MiB |
| 256 (supplementary) | A-only | 33/180 (18.33%) | 33/180 | 6.986 MiB |
| 256 (supplementary) | B-only | 61/180 (33.89%) | 103/180 | 6.985 MiB |
| 256 (supplementary) | A+B | 52/180 (28.89%) | 70/180 | 6.973 MiB |
| 512 | SnapKV | 65/180 (36.11%) | 124/180 | 14.000 MiB |
| 512 | A-only | 56/180 (31.11%) | 100/180 | 13.986 MiB |
| 512 | B-only | 62/180 (34.44%) | 136/180 | 13.962 MiB |
| 512 | A+B | 61/180 (33.89%) | 128/180 | 13.973 MiB |
| 1,024 | SnapKV | 62/180 (34.44%) | 142/180 | 28.000 MiB |
| 1,024 | A-only | 62/180 (34.44%) | 139/180 | 27.986 MiB |
| 1,024 | B-only | 63/180 (35.00%) | 154/180 | 27.989 MiB |
| 1,024 | A+B | 62/180 (34.44%) | 153/180 | 27.972 MiB |

The byte caps are 7, 14, and 28 MiB. The packed estimates include KV payload and quantization metadata. The simulation retained full-size KV tensors, which used 354.961 MiB on average.

### Paired comparisons

Left-only and right-only count questions answered correctly by exactly one method. The p-values are two-sided exact McNemar results.

| Budget | Left vs right | Left only | Right only | p |
|---|---|---:|---:|---:|
| 256 | SnapKV vs A-only | 16 | 7 | 0.09314 |
| 256 | B-only vs A+B | 17 | 8 | 0.1078 |
| 256 | A-only vs A+B | 7 | 26 | 0.001319 |
| 512 | SnapKV vs A-only | 13 | 4 | 0.04904 |
| 512 | B-only vs A+B | 4 | 3 | 1 |
| 512 | A-only vs A+B | 4 | 9 | 0.2668 |
| 1,024 | SnapKV vs A-only | 2 | 2 | 1 |
| 1,024 | B-only vs A+B | 3 | 2 | 1 |
| 1,024 | A-only vs A+B | 4 | 4 | 1 |

SnapKV led at 512 (65/180). B-only led at 1,024 (63/180) and at 256 (61/180). At 256, A+B answered 19 more questions correctly than A-only and 9 fewer than B-only. The primary experiments did not meet the proposal's criterion that A+B significantly outperform both components.

## Result files

The [machine-readable summary](../results/member_c_experiment_results.json) contains the same metrics and records the settings for each run. Its file paths refer to the local per-run JSONL predictions and their run metadata. Those generated files stay local under the [repository results guide](../results/README.md).
