# LongBench PassageRetrieval-en · Llama 3.2 3B native FP8

The [complete Google Drive archive](https://drive.google.com/file/d/15kcgnULuwWP1VGJ2F75EIbOBu63G8cKl/view) contains the 13 prediction files, run metadata, validation output, logs, and four plots. The [aggregate JSON](../results/member_c_llama_fp8_results.json) contains the counts, rates, and paired tests.

All runs used the original 180 held-out inputs and the frozen Qwen compression settings. Each agreement score uses its own model's Full-KV predictions.

| Pairs/head | Method | Correct | Agreement | Logical KV (MiB) |
|---:|---|---:|---:|---:|
| Full | Full KV | 174/180 (96.7%) | 180/180 (100.0%) | 1377.23 |
| 256 | SnapKV | 137/180 (76.1%) | 136/180 (75.6%) | 28.00 |
| 256 | A-only | 99/180 (55.0%) | 98/180 (54.4%) | 27.95 |
| 256 | B-only | 169/180 (93.9%) | 171/180 (95.0%) | 27.94 |
| 256 | A+B | 149/180 (82.8%) | 147/180 (81.7%) | 27.89 |
| 512 | SnapKV | 171/180 (95.0%) | 174/180 (96.7%) | 56.00 |
| 512 | A-only | 168/180 (93.3%) | 170/180 (94.4%) | 55.95 |
| 512 | B-only | 172/180 (95.6%) | 176/180 (97.8%) | 55.85 |
| 512 | A+B | 172/180 (95.6%) | 176/180 (97.8%) | 55.89 |
| 1024 | SnapKV | 174/180 (96.7%) | 177/180 (98.3%) | 112.00 |
| 1024 | A-only | 173/180 (96.1%) | 177/180 (98.3%) | 111.95 |
| 1024 | B-only | 173/180 (96.1%) | 179/180 (99.4%) | 111.96 |
| 1024 | A+B | 174/180 (96.7%) | 178/180 (98.9%) | 111.89 |

## Paired exact McNemar tests

| Family | Budget | Comparison | Left only | Right only | p | Holm p |
|---|---:|---|---:|---:|---:|---:|
| primary | 512 | SnapKV vs A-only | 4 | 1 | 0.375 | 1 |
| primary | 512 | A-only vs A+B | 1 | 5 | 0.2188 | 1 |
| primary | 512 | B-only vs A+B | 1 | 1 | 1 | 1 |
| primary | 1024 | SnapKV vs A-only | 1 | 0 | 1 | 1 |
| primary | 1024 | A-only vs A+B | 0 | 1 | 1 | 1 |
| primary | 1024 | B-only vs A+B | 0 | 1 | 1 | 1 |
| supplementary | 256 | SnapKV vs A-only | 40 | 2 | 4.111e-10 | 8.222e-10 |
| supplementary | 256 | A-only vs A+B | 3 | 53 | 8.137e-13 | 2.441e-12 |
| supplementary | 256 | B-only vs A+B | 22 | 2 | 3.588e-05 | 3.588e-05 |

## Research questions

- **Full KV.** Llama 174/180 (96.7%), Qwen 56/180 (31.1%).
- **256 pairs/head.** B-only minus SnapKV agreement: Llama +19.4 pp, Qwen +29.4 pp. A-only minus SnapKV accuracy: Llama -21.1 pp, Qwen -5.0 pp. A+B minus A-only / B-only accuracy: Llama +27.8 / -11.1 pp, Qwen +10.6 / -5.0 pp.
- **512 pairs/head.** B-only minus SnapKV agreement: Llama +1.1 pp, Qwen +6.7 pp. A-only minus SnapKV accuracy: Llama -1.7 pp, Qwen -5.0 pp. A+B minus A-only / B-only accuracy: Llama +2.2 / +0.0 pp, Qwen +2.8 / -0.6 pp.
- **1024 pairs/head.** B-only minus SnapKV agreement: Llama +1.1 pp, Qwen +6.7 pp. A-only minus SnapKV accuracy: Llama -0.6 pp, Qwen +0.0 pp. A+B minus A-only / B-only accuracy: Llama +0.6 / +0.6 pp, Qwen +0.0 / -0.6 pp.

## Implementation and limitations

The loader streams original safetensors into a meta-initialized model, with E4M3FN decoder projection weights and dynamically scaled E4M3FN activations for native CUDA GEMM. Projection outputs, embeddings, output head, and the dense KV tensors use FP16. The compression planner and original answer parsing are reused. Agreement compares the parsed paragraph IDs.

Model architecture, size, and weight precision vary simultaneously across the two models. The three Llama budgets are 28, 56, and 112 MiB across the model. The corresponding Qwen budgets are 7, 14, and 28 MiB. Eviction masks and fake quantization preserve dense backing storage. Logical byte savings and measured tensor storage are distinct, and the study does not establish GPU memory reduction or acceleration.

## Reproduction

Use a CUDA device with native FP8 support and install Matplotlib for report generation. The experiment used PyTorch 2.5.1+cu121 and Transformers 4.55.2. Cache the complete pinned checkpoint before enabling offline mode.

```powershell
python -m pip install matplotlib
$env:HF_HUB_OFFLINE = "1"
python scripts/validate_llama_fp8.py --model unsloth/Llama-3.2-3B-Instruct --revision 006f5dcd1393c3add266de40994ba96225e9689d --out results/llama_fp8/validation.json
python scripts/run_llama_fp8.py
python scripts/report_llama_fp8.py
```


## Figures

- [Llama accuracy](https://drive.google.com/file/d/1ATT_IEwH2cxKr4DwYkO1Lz0o9mYew3_8/view) and [Llama Full-KV agreement](https://drive.google.com/file/d/186NeENpJAsltBlzd5hPvbvzM2irB89Ii/view)
- [Cross-model accuracy](https://drive.google.com/file/d/1Deyd2opcW50s4CAo-bRpbi6J7BLXaSUo/view) and [cross-model Full-KV agreement](https://drive.google.com/file/d/1ehzVyaVFI4hxR11h_V-PrtzzeXaZkwKt/view)
