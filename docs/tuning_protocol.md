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

- D1: `instruction`. Over 4 methods x budget 512 on the 20 tuning examples: `tail` 21/80 correct,
  31/80 agree with Full; `instruction` 29/80 correct, 52/80 agree with Full.
  Code 7a649b8 (includes pooling fix 8f4b040), 155 tests passed, every prediction within the byte cap.
  Per method (correct / agree): snapkv 5/4 -> 7/16, a_only 4/5 -> 6/5, b_only 6/15 -> 7/18, a_plus_b 6/7 -> 9/13.
- D2: alpha = 0.25. Over a_only + a_plus_b at budget 512 with instruction scoring (out of 40):
  alpha 0.25: 15 correct, 30 agree with Full; alpha 0.5: 15 correct, 18 agree; alpha 1.0: 1 correct, 6 agree.
  Tie on correct count broken by agreement with Full. Accuracy and agreement fall as alpha grows;
  the best value is at the lower end of the tested range. Code 7a649b8.
- D3: keep 1,024. At 1,024, predictions differ from Full on 2/20 examples (snapkv, a_only, b_only)
  and 3/20 (a_plus_b), which meets the rule. At 256 (correct / agree with Full): snapkv 5/4,
  a_only 1/2, b_only 9/17, a_plus_b 7/6.
- Final settings and commit: `--score-window instruction`, alpha = 0.25 for a_only and a_plus_b,
  budgets 512 and 1,024, all fixed settings above. Code 7a649b8 (includes pooling fix 8f4b040).

## Amendment before any held-out compressed run (Nov 28, 2026)

After seeing the tuning results, and before running any compressed method on the 180 held-out
examples, the team adds budget 256 as a **secondary** analysis, because the methods differ most at
this budget on the tuning set. Budgets 512 and 1,024 remain the primary comparison defined by this
protocol. Results at 256 are reported separately and labelled as a post-tuning addition.
- Final settings and commit: ...