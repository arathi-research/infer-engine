# Public 141 · What the hardest repair costs

[Issue #141](https://github.com/arathi-research/infer-engine/issues/141) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/ec68d70b5046c5af887496529227ef6f9532fa20) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52559567118)

**Blocked.** On settlement, fresh fallback cut the largest input bill from 8,336 to 4,720 tokens, but generated up to 898 instead of 854. Unrestricted retry reached 9,166 inputs and 1,365 outputs. The latency gate is blocked.

## Per-task tails

Use the [actual mirrored starts](public-137.md), not synthetic expansions or inferred retries. For each task charge every call through the last observed verdict on the path. Eager starts with full context and can revise it. Fresh starts short and can issue one pristine full request. Insured can revise that full answer once. Only the public check triggers a second or third call. Feedback counts actual requests responding to a failed full answer, not the pristine fallback.

The first four numerical columns are final counts among six repairs. Public and independent failures may overlap; silent means public pass with independent failure. The last five columns are nearest-rank p90 per task, which here is **also the maximum** because ceil(0.90 × 6) = 6. Compute each column separately; the extrema need not come from the same task.

| Group | Start | Route | Solved | Public fail | Independent fail | Silent | Calls | Extra | Feedback | Inputs | Outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dispatch | S1 | eager | 6 | 0 | 0 | 0 | 1 | 0 | 0 | 2,167 | 244 |
| dispatch | S1 | fresh | 6 | 0 | 0 | 0 | 1 | 0 | 0 | 432 | 225 |
| dispatch | S1 | insured | 6 | 0 | 0 | 0 | 1 | 0 | 0 | 432 | 225 |
| dispatch | S2 | eager | 6 | 0 | 0 | 0 | 1 | 0 | 0 | 2,167 | 244 |
| dispatch | S2 | fresh | 6 | 0 | 0 | 0 | 1 | 0 | 0 | 432 | 225 |
| dispatch | S2 | insured | 6 | 0 | 0 | 0 | 1 | 0 | 0 | 432 | 225 |
| settlement | S1 | eager | 3 | 3 | 3 | 0 | 2 | 1 | 1 | 8,336 | 854 |
| settlement | S1 | fresh | 3 | 3 | 2 | 0 | 2 | 1 | 0 | 4,720 | 894 |
| settlement | S1 | insured | 3 | 3 | 3 | 0 | 3 | 2 | 1 | 9,166 | 1,365 |
| settlement | S2 | eager | 2 | 4 | 2 | 0 | 2 | 1 | 1 | 8,336 | 854 |
| settlement | S2 | fresh | 3 | 3 | 3 | 0 | 2 | 1 | 0 | 4,720 | 898 |
| settlement | S2 | insured | 3 | 3 | 3 | 0 | 3 | 2 | 1 | 9,122 | 1,325 |

Dispatch needed no retries. On settlement the largest insured input bill was 830 tokens above the eager maximum. The highest output count grew by 511. These are work counts, not seconds. Neither candidate lost a verified new repair against either eager start. The historical regression remains a separate unresolved risk for fresh; it is not part of this count.

## Paired uncertainty

Require a solve on **both** starts before counting a task as solved by a route. Compare that binary outcome to eager by task identity. Each of the six tasks contributes once per group. Use an exact two-sided sign test on discordant pairs, not attempts or duplicated starts.

| Group | Route | Lost | Gained | Discordant | Exact two-sided p |
| --- | --- | --- | --- | --- | --- |
| dispatch | fresh | 0 | 0 | 0 | 1.0 |
| dispatch | insured | 0 | 0 | 0 | 1.0 |
| settlement | fresh | 0 | 1 | 1 | 1.0 |
| settlement | insured | 0 | 1 | 1 | 1.0 |

There was only one discordant settlement task, insufficient to establish a quality advantage. Zero discordances on dispatch do not establish equivalence. Passing also requires p90 time through verification ≤1.10× eager in every domain and crossing. Host paging invalidated both starts for timing; no such ratio is available. Retain the counts, do not change serving behavior.

## Reproduction

Run [`deep256_escalation_tail.study`](../../../research/qwen4/deep256_escalation_tail.py) on the original private public 137 directory. The [input reader](../../../research/qwen4/deep256_dual_inputs.py) checks the source plan, journal and evidence against their frozen pins. This is an offline comparison, not another reservation. No timing is authorized. The focused local checks passed (12 tests); portable CI also passed on the measured revision.

- Source plan SHA-256: `88f78076f5771dc307e2b6ee927287c88b22ebe2a93dc8c45e0d31d8e775262c`
- Source journal SHA-256: `a0b041f6550a04800e14b811101d5723d151f45bfa1f4916d32fd1a5e8ea734a`
- Source evidence SHA-256: `76994c9b525a6efd89b1c31d56956bcb9824535ebabbb073383b4c4aa8521e93`
- Aggregate SHA-256: `fa7b85613ce55279e953c4c7d5e3766b632c7801ebc2db837b078831872bacdc`
