# Public 132 · A static 2 GiB expert mirror

[Issue #132](https://github.com/arathi-research/infer-engine/issues/132) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/b08775b984820e6a7e5aa7999118fa645a606fac) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52549680578)

**Retain.** Initial usage was identical for all 3,842 eligible experts. The tie-breaker saved 33.8% and 33.3% of removable return traffic, below 75%. The same-sized hindsight oracle covered all removable returns.

## Placement, not just capacity

Start with [public 49](public-49.md) and reconcile the [public 103](public-103.md) stock trace: 1,105 launches, 273 snapshots, 1,261 applied swaps and none pending. Preserve actual admission, transfer direction, staging, delayed publication and forced drains. Warm-up had no transfers; the terminal tool had 11 uploads and three returns. Neither trains the oracle. Writers are grouped separately.

At load, 2 GiB covers 1,260 whole blobs of 1,703,936 bytes. The fixed rule takes the lowest initial usage, breaking ties by ascending flattened pair index. Since **every initial score tied**, it is just an index prefix. The control takes the midpoint of each equal-size index bucket. A single hindsight set ranks by pooled writer returns and is **not** a feasible online selection rule. No arm learns or retains new pairs.

| Writers | Backing | Load MiB | Upload MiB | Return MiB | Saved MiB | Of removable |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | Initial usage | 2,047.500 | 1,893.125 | 1,014.000 | 515.125 | 33.8% |
| 16 | Even spacing | 2,047.500 | 1,893.125 | 1,046.500 | 482.625 | 31.7% |
| 16 | Pooled oracle | 2,047.500 | 1,893.125 | 4.875 | 1,524.250 | 100.0% |
| 16 | All initial | 6,243.250 | 1,893.125 | 4.875 | 1,524.250 | 100.0% |
| 6 | Initial usage | 2,047.500 | 138.125 | 30.875 | 13.000 | 33.3% |
| 6 | Even spacing | 2,047.500 | 138.125 | 34.125 | 9.750 | 25.0% |
| 6 | Pooled oracle | 2,047.500 | 138.125 | 4.875 | 39.000 | 100.0% |
| 6 | All initial | 6,243.250 | 138.125 | 4.875 | 39.000 | 100.0% |

Of the stock 941 and 27 returns, 938 and 24 concern an initially unbacked pair. The denominators include repeated returns of those pairs, not all exchanges. A preload covering all 3,842 initial pairs still leaves three returns per group outside the candidate set. In contrast, public 103’s immutable diagnostic also kept later arrivals. Its 2 GiB FIFO alone saved only five and three copies. There are no additional uploads in this fixed schedule.

**Decision:** reject the initial-usage rule. The gap to the oracle suggests trying a victim ranking trained on independent traces before shrinking the full arena. No ranking derived from these writer outcomes should be tested on these same writers. No live workload, reservation, API generation or deployment. This comparison cannot determine throughput, latency, output quality or the safety of a future run.

## Reproduction

Run [`deep256_victim_prior.study`](../../../research/qwen4/deep256_victim_prior.py) on the sealed public 49 trace. The reader verifies the original control counts before comparing the four fixed sets. The focused local checks passed (10 tests); portable CI also passed on the measured revision.

- Events SHA-256: `7234e9d9de39a5d3be9d6d57161ea7f278039d54878ecb78570d5d0d63284cad`
- Aggregate SHA-256: `be5672524c6883e2346ba5a7f81fa6e41868f97c4a1a9f8f171113f50f41480c`
