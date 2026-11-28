# Stage 5 tuning protocol (fixed before any compressed held-out run)

Written by Member A on Nov 27, 2026, after the pooling fix. All settings are chosen on the
**20 tuning examples only**. The 180 held-out examples are run once, after this protocol is complete.
The Full FP16 held-out baseline (56/180) already exists; it is not used for any choice below.

## Fixed settings

Qwen2.5-1.5B-Instruct (revision `989aa79`), FP16, greedy decoding, 32 new tokens, query-chunked prefill
of 128 rows, `--budget-accounting exact`, 4 sink tokens, `--window 64` protected suffix tokens,
max-pool kernel 7 (inside the candidate range only), precision shares 50/25/25, group size 32.
All runs use the code version that includes the pooling fix.

## Metrics on the tuning set

- **Accuracy**: correct paragraph IDs out of 20 (official LongBench scorer, score = 1).
- **Agreement with Full**: share of examples where the predicted paragraph equals the Full FP16 prediction.
  It measures how well compression preserves the full-cache behaviour. Used as the first tie-breaker.

## Decisions, in this order

| Step | Question | Runs (20 examples each) | Rule |
| --- | --- | --- | --- |
| D1 | Scoring Queries: last 64 tokens (`tail`) or answer instruction (`instruction`)? | 4 methods x budget 512 x 2 options = 8 | Higher total correct over the 4 methods (out of 80); tie -> higher agreement with Full; tie -> `tail` (proposal default) |
| D2 | Entropy temperature alpha in {0.25, 0.5, 1.0} | `a_only` and `a_plus_b` at budget 512 with the D1 choice; alpha 0.5 reused from D1 -> 4 new | Higher total correct over the two methods (out of 40); tie -> higher agreement with Full; tie -> smaller alpha. The same alpha is used for both methods |
| D3 | Second budget: 1,024 (proposal) or 256? | 4 methods x {256, 1,024} with D1 and D2 choices = 8 | Keep 1,024 if at least one compressed method's prediction differs from Full on at least 2 of the 20 examples at 1,024; otherwise use 256, because 1,024 cannot separate the methods |

Budget 512 is always kept. Total: 20 runs, 400 inferences.

## After the decisions

1. Record the final settings and the code commit in this file.
2. Run the 4 compressed methods x 2 budgets on the 180 held-out examples once. No setting is changed afterwards.
3. Report accuracy, agreement with Full, and McNemar's exact test for SnapKV vs A-only, B-only vs A+B,
   and A-only vs A+B, as in the proposal.
4. List every tuning run in the report appendix, including the settings that were not chosen.

## Results (fill in after each step)

- D1: ...
- D2: ...
- D3: ...
- Final settings and commit: ...