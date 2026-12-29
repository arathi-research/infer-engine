# Public 161 · Available RAM is not free huge-page capacity

[Issue #161](https://github.com/arathi-research/infer-engine/issues/161) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/48371fb527f0b7d66e015def3a78ad559d4a9942) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52576530992)

**Retain.** Linux estimated 42.025 GiB available at the low point, but only 6.119 GiB was free in Normal-zone blocks of at least 2 MiB. One inbound page also failed the quiet screen.

## One passive minute

The existing stock worker stayed bound throughout 61 observations in 60.009 s. Maximum bracketed interval 1.014 s; one boot, complete gauge and counter coverage, no reset. No allocation, model request, kernel setting or service transition.

| Gauge (GiB) | Sampled minimum | Sampled maximum |
| --- | --- | --- |
| MemAvailable | 42.025 | 42.054 |
| MemFree | 7.287 | 7.316 |
| Shmem | 11.268 | 11.268 |
| Cached | 46.025 | 46.025 |
| AnonHugePages | 0.000 | 0.000 |
| Clean file proxy | 34.755 | 34.757 |
| Free Normal blocks ≥2 MiB | 6.119 | 6.121 |

Clean file proxy is max(0, Cached − Shmem − Dirty − Writeback), **not** an independent pool to add to available memory. The buddy sum counts bytes across Normal-zone free orders ≥2 MiB, not a contiguous 16.25 GiB allocation, locked page entitlement, or a forecast after draining stock. Even the maximum is 10.129 GiB short of the arena size. Both transparent huge-page enablement and defrag reported `madvise` throughout.

## Counter deltas

One swap-in page and zero writes, both inside the kernel observations and across the enclosing stock fences. Direct and background scans and steals were all zero. Compaction stalls, failures and successes were zero, as were THP fault allocations, fallbacks and collapses. Neither partial nor full memory PSI advanced. A nonzero swap-in does not prove reclaim pressure or identify a process. It also cannot be called a quiet minute. No timing authority follows from this census; admission still requires a separate instrumented preflight. The prior stop remains unchanged.

## Reproduction

Use [`deep256_reclaim_baseline.capture`](../../../research/qwen4/deep256_reclaim_baseline.py) once with a new private destination and the original worker present. Replay the sealed input with `study(path)`; only the aggregate is public. The focused local checks passed (19 tests); portable CI also passed on the measured revision.

- Sealed sample SHA-256: `eec94309df94b37b4aeeae78106e802714a54f89d07f48a783f7dd05b42de824`
- Aggregate SHA-256: `94dc8157c34fd0101e035eb37c062cbd61442a8016343ab440554f6e5f971331`
