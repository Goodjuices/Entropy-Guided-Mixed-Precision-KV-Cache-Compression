# D1 tuning results

D1 selects which part of the prompt to use when scoring KV positions. We evaluated the same 20 LongBench PassageRetrieval-en tuning examples with both options for each method.

- `tail` scores with the final 64 prompt tokens.
- `instruction` scores with the 31 tokens of the official answer instruction.

Both options protect the first 4 and last 64 prompt tokens. The budget is 512 FP16-equivalent KV pairs per head (14 MiB across the model), including partial quantization group metadata. The Full FP16 reference answered 7/20 correctly.

| Method | Tail correct | Instruction correct | Tail same answer as Full | Instruction same answer as Full |
|---|---:|---:|---:|---:|
| SnapKV | 5/20 | 7/20 | 4/20 | 16/20 |
| A-only | 4/20 | 6/20 | 5/20 | 5/20 |
| B-only | 6/20 | 7/20 | 15/20 | 18/20 |
| A+B | 6/20 | 9/20 | 7/20 | 13/20 |
| **Total** | **21/80** | **29/80** | **31/80** | **52/80** |

**D1 selects `instruction` for D2.** It produced 8 more correct predictions across the four methods. The [tuning protocol](tuning_protocol.md) selects the option with the higher total correct count. Agreement with Full is the first tie-breaker and counts matching paragraph numbers even when both answers are wrong.

## Run details

- Repository commit `7a649b8`, including the candidate-only pooling fix in `8f4b040`. All 155 tests passed.
- Qwen2.5-1.5B-Instruct at revision `989aa79`, FP16, greedy decoding, at most 32 generated tokens, and 128-row chunked prefill. Runs used an RTX 4070 Laptop GPU.
- Entropy methods used alpha 0.5. The mixed-precision methods used FP16/INT8/INT4 byte shares of 50%/25%/25% and quantization groups of 32.
- All eight runs covered the [same 20 tuning IDs](../data/splits.json). All 160 predictions were re-scored and passed their estimated byte caps.

The per-example predictions and run metadata are available in the D1 handoff bundle. The table summarizes the tuning split.
