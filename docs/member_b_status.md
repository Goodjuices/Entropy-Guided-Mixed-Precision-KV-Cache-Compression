# Member B completion and evidence

Updated November 24, 2026. Member B's implementation and baseline checks are
complete. The shared Stage 1 experiments have now also been reported complete
by Member C. This update incorporates C's fixed splits and evaluation code;
it does not claim that B reran C's 200 GPU inferences on the Mac.

## Responsibilities and results

| Requirement | Result | Evidence and attribution |
| --- | --- | --- |
| Full-cache inference infrastructure | Implemented; resumable per-example records, timing, OOM/error records, no truncation | B: `scripts/run_full_cache.py` and tests |
| Full-cache inference on 200 examples | C reports 20 tuning + 180 held-out successes; no OOM or truncation | C: `docs/member_c_evaluation.md`, commit `d703cf422a9b764da56be07db29bd59c4f65597d` |
| 20-example full-cache gate | C reports 7/20 = **35%**, above the approximately 30% threshold | C's same committed report; retain Qwen2.5-1.5B for this gate |
| Held-out full-cache baseline | C reports 56/180 = **31.11%** | Same report; not used for selecting window or compression settings |
| SnapKV reference comparison | Three real prompts; aligned kernel=1/no-sink selections match all 512 positions in both heads | B: `docs/snapkv_check.md`; native pooling/sink differences and numerical discrepancies explicitly documented |
| Observation-window inspection | Three real prompts: 41 suffix tokens after abstract; w=32 contains no abstract tokens | B: `docs/snapkv_check.md` |
| Integration with C's code | Canonical splits and exact official prompt verified; combined tests pass | Locally validated against the downloaded official 200-example dataset |

C's report names the hardware as RTX 4070 Laptop 8 GB, PyTorch 2.5.1+cu121,
Transformers 4.55.2, FP16, greedy decoding, 32 maximum new tokens, and 128-row
query-chunked prefill. The model revision is
`989aa7980e4cf806f80c7fef2b1adb7bc71aa306`.

B's successful Mac feasibility runs are separate: one full-cache and one
SnapKV example, neither answered correctly. Their purpose was to test execution
and memory feasibility. They are not substituted for C's tuning/test results.

## Evidence boundary

The 35% and 31.11% figures are attributed to C's committed report. The raw
prediction JSONL and metadata files are Git-ignored and are not present in this
checkout. B has **not independently re-scored those 200 predictions**, measured
their CUDA peaks, or verified their per-record timings. Obtain the original
artifacts from C before claiming an independent result audit or publishing
reproducibility artifacts. Do not manufacture missing per-example records from
aggregate counts.

C's report is the evidence for completed shared inference; B's local tests and
prompt audit establish code/split integration. A repeat 200-example Mac run is
not necessary merely to transfer task ownership, and would take several hours.

## Split and dataset verification

The manifest equals C's canonical algorithm: sort the 200 IDs, shuffle with
Python `random.Random(576)`, then take 20 tune and 180 test. All IDs are unique,
the partitions are disjoint, and their union equals the official local dataset.

- Split SHA-256: `2f928e22ab99eb0a218211f6380c3883ce6b49ee4444e0011ae4b10277dd1a61`
- Dataset SHA-256: `0f34d2955bfc9bd21ccaa3f4c5aa4e41263aaf83d3fb6002ff7118c134f1eabd`
- C's prompt matches B's untruncated official LongBench prompt exactly.

The integrated test suite passes **76 tests** on the Mac. A fresh tokenization
audit uses `--adapter team` and the canonical split file. This validates prompt
construction; it must not be described as 200 new model-inference runs. The
fresh audit completed all 200 prompts with zero failures. Token lengths by split:

| Split | Count | Minimum | Mean | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Tune | 20 | 10,919 | 12,608.45 | 15,582 |
| Test | 180 | 10,412 | 12,981.42 | 15,670 |

The held-out lengths match C's committed report exactly, providing an independent
check of the split/prompt correspondence, but not of predictions or accuracy.

## Handoff to A and the team

The following text is ready for the user to post in the team chat. It has not
been sent automatically:

> Part B's full-cache runner and SnapKV checks are ready and integrated with C's
> fixed splits. C reports full-cache tuning accuracy of 7/20 (35%), so the 1.5B
> model passes our approximately 30% gate. C also reports all 180 held-out inputs
> completed, with 56/180 correct (31.11%), zero OOM and zero truncation. Together
> these cover all 200 Stage 1 inputs. Please retain/share the raw JSONL and run
> metadata so we can audit and archive the evidence. For A: the final 32 prompt
> tokens miss the abstract in all three prompts inspected; there are 41 suffix
> tokens after it. Choose w on the canonical tuning split. The planner also
> pools across the protected-window boundary, unlike reference SnapKV; this
> difference is documented, and A should decide whether to retain/disclose or
> revise it. Native default SnapKV selections differ from kvpress; with aligned
> settings, all selected positions matched on three real prompts.

No claim is made that the team chat notification has been delivered. Posting
this handoff remains a user action unless the user explicitly asks for a message
to be sent through an available communication channel.

## Reproduce or audit the full-cache results

After C shares the original JSONL files and companion `.meta.json` files:

```bash
python -m eval.stats --split tune results/member_c_full_tune.jsonl
python -m eval.stats --split test results/member_c_full_test.jsonl
```

`member_c_full_tune.jsonl` is a suggested local filename; C's report does not
specify the original tuning JSONL filename. Use the actual supplied file.
These commands validate split coverage and stored scoring consistency. Also
compare each prediction against its dataset answer and inspect token counts,
OOM/truncation flags, timings, and metadata before calling this a raw-data audit.

For an independent rerun, the integrated B runner is ready:

```bash
python scripts/run_full_cache.py --adapter team --method full \
  --splits data/splits.json --split all \
  --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 \
  --device mps --dtype float16 --prefill-chunk-size 128 \
  --max-new-tokens 32 --out results/member_b_full_all.jsonl
```

Use CUDA on a suitable GPU; keep chunk size 128 for the reported protocol.
Do not mix rows from different hardware/software runs into one result file.
