# Public 131 · Preserving a full retry after short-first failure

[Issue #131](https://github.com/arathi-research/infer-engine/issues/131) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/201a19ed85ccdc079d3d048fff50016220d93ab5) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52548989433)

**Retain.** On fixed historical writers, keeping the full retry recovered the one previously lost repair. All eight crossings preserved every eager solve and saved at least 25% of uncached input tokens, but used more calls.

## Matched replay, not an online result

Cross both starts of the 16-repair and six-transfer cohorts in [public 97](public-97.md). Eager sends the full context and, on a primary failure, its actual feedback retry. The old short policy sends a short call, then tries the original full body without feedback only after a public failure. Insurance also retains the **full writer’s own** recorded revision if that writer fails its public checks. No independent grade can trigger another call. Each task uses at most one call more than eager. Grade the final attempt only; require coverage of the union of eager solves by identity, not just equal counts.

## Solved / calls / uncached input tokens

| Cohort | Short × full | Eager | Old short | Insured | Saved vs eager | Spare tokens at 25% gate |
| --- | --- | --- | --- | --- | --- | --- |
| repairs | A1 × both | 14 / 19 / 106,412 | 15 / 20 / 28,355 | 15 / 21 / 34,602 | 67.48% | 45207 |
| repairs | A2 × both | 14 / 19 / 106,412 | 13 / 23 / 44,918 | 14 / 26 / 62,598 | 41.17% | 17211 |
| transfer | A1 × both | 4 / 8 / 27,305 | 4 / 9 / 13,082 | 4 / 11 / 20,342 | 25.50% | 136 |
| transfer | A2 × both | 4 / 8 / 27,305 | 4 / 9 / 13,082 | 4 / 11 / 20,342 | 25.50% | 136 |

Each row represents two identical summaries, one per full start; these are not independent samples. Short A2 previously lost the same repair in both crossings. Retaining full feedback recovered it both times. On transfer there was no recovery: the two additional calls over the old short policy added 7,260 inputs with just 136 tokens left to the bound. Count the entire prompt of each call, including retry payloads. Extra decoding and cold startup are unpriced. The replay assumes fixed outputs even when call order and cache history change. It supports a prospective comparison, not deployment.

No live workload, reservation, API generation or deployment. This comparison cannot determine throughput, latency, output quality or the safety of a future run.

## Reproduction

Run [`deep256_retry_insurance.study`](../../../research/qwen4/deep256_retry_insurance.py) on the ordered pair of original epoch 43 and public 89 roots. `regression` on the same validated source bundle selects the sole previously lost repair for the prospective panel. The focused local checks passed (16 tests); portable CI also passed on the measured revision.

- Full-plan SHA-256: `490ff33521d96cf2258bedc728312dfd75352e412446027955944a210d1c752c`
- Direct-plan SHA-256: `9a541251aa9dfd366a98bb31933dcfc9934542d6e3ab2ac7bb8fd6fd06d4294d`
- Regression task and prompt SHA-256: `990d20897f8f4c20b4dd6a43c5acf86bb7a2cc48a3bf0b3653a033d25ac91a0c`
- Aggregate SHA-256: `f40564cd473bea4e4c024d0f928ef8a17c31dea2b6033ad153bcd88d1e10d6d2`
