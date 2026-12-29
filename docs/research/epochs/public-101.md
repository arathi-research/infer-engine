# Public 101 · Predicting the next CPU expert

[Issue #101](https://github.com/arathi-research/infer-engine/issues/101) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/7b9213382b1af8e54c1f966b09a748fd2bcb0754) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52429819801)

**Retain.** The previous CPU miss beats a residency-blind guess but is right only 13.5% and 6.8% of the time. Staging whole experts would waste over 7 GiB across the two groups. Keep demand loading.

## One target per layer visit

The [public 49](public-49.md) tap recorded 43,640 physical writer dispatches. Width-12 requests are split, not collapsed. The [public 50](public-50.md) CPU reference has 5,847 jobs / 6,775 rows in the first 16 writers and 778 jobs / 815 rows in the six transfer writers. These are fixed diagnostic routes, not evidence that the tapped binary qualifies or that the stock model runs faster.

Predict the expert with the most rows at the last visit to the **same layer**. Break ties in recorded order. `previous_miss` considers only CPU jobs; an all-GPU visit clears it. `naive` considers all jobs. Start empty per writer and score before considering any job from the next physical visit. A correct target is an actual CPU job, not just a repeated expert. The two groups contain 30,520 and 13,120 visits.

| Group | Policy | Staged | Correct jobs | Rows | Precision | Job coverage | Row coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| original | no_prefetch | 0 | 0 | 0 | — | 0.0% | 0.0% |
| original | naive | 29880 | 11 | 33 | 0.037% | 0.2% | 0.5% |
| original | previous_miss | 4607 | 621 | 893 | 13.5% | 10.6% | 13.2% |
| transfer | no_prefetch | 0 | 0 | 0 | — | 0.0% | 0.0% |
| transfer | naive | 12880 | 1 | 1 | 0.008% | 0.1% | 0.1% |
| transfer | previous_miss | 716 | 49 | 55 | 6.8% | 6.3% | 6.7% |

## Why a better predictor still loses

| Group | Policy | CPU jobs with no target | Absent | Already on GPU | Staged MiB | Unused MiB |
| --- | --- | --- | --- | --- | --- | --- |
| original | no_prefetch | 5847 | 0 | 0 | 0.0 | 0.0 |
| original | naive | 31 | 6109 | 23760 | 48555.0 | 48537.1 |
| original | previous_miss | 3661 | 3931 | 55 | 7486.4 | 6477.2 |
| transfer | no_prefetch | 778 | 0 | 0 | 0.0 | 0.0 |
| transfer | naive | 1 | 1988 | 10891 | 20930.0 | 20928.4 |
| transfer | previous_miss | 690 | 664 | 3 | 1163.5 | 1083.9 |

Count 1,703,936 bytes per full expert staged. These are hypothetical bytes, not measured PCIe traffic. Even the better rule wastes 3,986 of 4,607 and 667 of 716 reads; most wrong targets are absent rather than GPU hits. Both miss 50% precision. Only the original group covers 10% of CPU jobs, although both beat the naive correct-job count. There is no basis for changing the live pool. A cache needs a separate reuse-distance test because its fills need not predict a single next visit.

## Reproduction

From `research/qwen4`, call [`deep256_miss_forecast.study(source)`](../../../research/qwen4/deep256_miss_forecast.py) with the private issue-49 capture directory. Exhaust the stream: final counters and boundary validation are part of the evidence. Serialize the returned object as sorted two-space JSON with a final newline. The focused local checks passed (22 tests); portable CI also passed on the measured revision.

- route stream: `4e3a3d23c36d3730da4f9b29a14cec44f1c25bd80ff66682e7768fa13b8ef1c9`
- exchange log: `7234e9d9de39a5d3be9d6d57161ea7f278039d54878ecb78570d5d0d63284cad`
- Aggregate SHA-256: `9701455de37697836d0d77bce4e87f10a167392027d864f7d5b5652d5f8c8972`
