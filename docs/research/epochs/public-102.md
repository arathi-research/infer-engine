# Public 102 · An extra GPU tier for repeated CPU experts

[Issue #102](https://github.com/arathi-research/infer-engine/issues/102) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/10b42d77d134aeaf14e3b363fbbdef4ded415d41) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52430448740)

**Retain.** At 128 MiB, LRU covered 35.7% and 43.3% of CPU rows but needed 1.92 and 1.34 fills per job saved. Reject full admission. The 256 MiB sensitivity still needed 41 more fills than hits on the original group.

## Fixed-route shadow cache

The [public 49](public-49.md) tap recorded 43,640 physical writer dispatches. Width-12 requests are split, not collapsed. The [public 50](public-50.md) CPU reference has 5,847 jobs / 6,775 rows in the first 16 writers and 778 jobs / 815 rows in the six transfer writers. These are fixed diagnostic routes, not evidence that the tapped binary qualifies or that the stock model runs faster.

Begin once with an empty independent cache. A job that missed the stock GPU is a hit here only if the same layer and expert were already present at the start of this dispatch. Update recency on hits and insert misses after dispatch. The state survives writer boundaries, including the 16/6 split. Stock GPU activity never fills, refreshes or evicts the extra entries. At 1,703,936 bytes each, these are storage-only ceilings, not reservations.

| Group | MiB | Slots | LRU jobs | FIFO jobs | LRU rows | Row share | Fills | Fill MiB | Evictions |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| original | 0 | 0 | 0 | 0 | 0 | 0.0% | 0 | 0.0 | 0 |
| original | 64 | 39 | 1266 | 1248 | 1567 | 23.1% | 4581 | 7444.1 | 4542 |
| original | 128 | 78 | 2004 | 1987 | 2421 | 35.7% | 3843 | 6244.9 | 3765 |
| original | 256 | 157 | 2903 | 2777 | 3498 | 51.6% | 2944 | 4784.0 | 2787 |
| transfer | 0 | 0 | 0 | 0 | 0 | 0.0% | 0 | 0.0 | 0 |
| transfer | 64 | 39 | 235 | 229 | 253 | 31.0% | 543 | 882.4 | 543 |
| transfer | 128 | 78 | 333 | 322 | 353 | 43.3% | 445 | 723.1 | 445 |
| transfer | 256 | 157 | 475 | 443 | 498 | 61.1% | 303 | 492.4 | 303 |

## Decision

The 128 MiB candidate needed at most one fill per saved CPU job, ≥20% row coverage and at least FIFO job coverage in each group. It beat FIFO by 17 and 11 jobs and covered at least 16 and 39 rows on every respective writer. The 4,288 combined fills to save 2,337 jobs are the blocker. These are **CPU** fractions, not all route decisions: the 2,774 rows equal just 0.147% of the panel’s weighted routes.

Larger capacity helps, but 256 MiB is a sensitivity, not a replacement candidate. The original group there still needed 2,944 fills to save 2,903 jobs. Fewer CPU jobs alone would not demonstrate GPU arithmetic parity, overlap, a safe memory margin or higher throughput. No memory was reserved and the running worker was not changed.

## Reproduction

From `research/qwen4`, call [`deep256_overflow_cache.study(source)`](../../../research/qwen4/deep256_overflow_cache.py) with the private issue-49 capture directory. Exhaust the stream: final counters and boundary validation are part of the evidence. Serialize the returned object as sorted two-space JSON with a final newline. The focused local checks passed (10 tests); portable CI also passed on the measured revision.

- route stream: `4e3a3d23c36d3730da4f9b29a14cec44f1c25bd80ff66682e7768fa13b8ef1c9`
- exchange log: `7234e9d9de39a5d3be9d6d57161ea7f278039d54878ecb78570d5d0d63284cad`
- Aggregate SHA-256: `5e5bf8b8ea0cab920d6bb761d9c5ddf86d29faaa18260364ca8d7861dda4915a`
