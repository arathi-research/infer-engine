# Public 67 · Recent-use singleton dispatch

[Issue #67](https://github.com/arathi-research/infer-engine/issues/67) · **Retain serving stock; advance the CPU candidate to pool testing.** The one-core screen passed, including the warm P-core case that failed [public 61](public-61.md). The comparisons support the two-block specialization against stock, not a general speed advantage of maintaining history over always using K512.

## What the trace supports

The [selector](../../../research/qwen4/deep256_reuse.cpp) uses the generic VNNI kernel on a recent P-core occurrence and stock AVX2 on a recent E-core occurrence. Otherwise it uses two-block AVX-VNNI. Recent means either of the last two singleton matrix offsets, including duplicates. New requests, slice starts and intervening wider CPU work clear history. Lookup and updates happen inside the timed interval, once per matrix. The x4 path is unchanged.

The [study](../../../research/qwen4/deep256_reuse_study.py) authenticated [public 49](public-49.md), including exact cuts and native CPU assignment for all 22 writers, before opening the original Q4_K down ranges. This was Qwen4 35B-A3B IQ4_XS, one 262,144-token slot, K8V4, MTP4, Strata `3c7556d8b940b6547927767161afed78926ca7e6` on Core i7-14700. Order is the route dump's order, not a reconstruction of actual per-thread schedules or a cache hit measurement. Wider jobs break reuse but are not timed. No prompts, weights or offsets are published.

| Writers | All CPU singletons | Recent in full stratum | Timed middle slice | Distinct in slice | Recent in slice |
|---|---:|---:|---:|---:|---:|
| 1–16 | 5,155 | 27 | 192 | 147 | 0 |
| 17–22 | 745 | 14 | 192 | 121 | 3 |

Across both slices and the two 96-job controls, all three arithmetic paths matched the independent [oracle](../../../research/qwen4/deep256_single_common.hpp) bitwise on **704,512 real rows from 344 matrices** per core type, with seeded Q8_K activations. Another 128 synthetic rows covered saturation, signed zero, nonuniform minima and width fallback. Placement, selected entry points, guards, output checksums and dispatch counts passed. Linked VEX YMM word-dot sites were 0/8/16 for stock/generic/K512. Rotation used 54 MiB vs 33 MiB LLC. The repeated matrix chose the warm branch 95/96 times; rotation never chose it.

## One-core results

Each case used 17 stock / generic / K512 / recent / K512 / generic / stock brackets. Columns are median ns per output row, using the faster of the two flank medians for each control. Negative percentages mean less time. These are new samples on pinned cores, not the measurements from public 61.

| Case | Stock | Generic | K512 | Recent | vs stock | vs generic | vs K512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| P early | 16.281 | 15.985 | 13.772 | 13.619 | −16.35% | −14.80% | −1.11% |
| P late | 15.478 | 15.031 | 13.247 | 13.143 | −15.09% | −12.56% | −0.79% |
| P warm | 11.338 | 10.825 | 11.230 | 10.971 | −3.24% | +1.35% | −2.31% |
| P rotating | 15.541 | 15.217 | 13.115 | 12.914 | −16.90% | −15.13% | −1.53% |
| E early | 33.184 | 34.069 | 31.882 | 31.989 | −3.60% | −6.11% | +0.34% |
| E late | 32.455 | 33.138 | 31.466 | 31.499 | −2.95% | −4.95% | +0.11% |
| E warm | 28.680 | 29.345 | 29.341 | 28.681 | +0.00% | −2.26% | −2.25% |
| E rotating | 33.796 | 34.529 | 32.040 | 32.156 | −4.85% | −6.87% | +0.36% |

Stock/recent P-core ratios had paired 95% bootstrap intervals **1.187–1.210** and **1.157–1.190** (10,000 complete-bracket resamples, seed 173). Both cleared 5% less time and stock flank drift of 0.31% and 0.54%. No gated secondary regression exceeded 3%. Independent recomputation matched the [sealed decision](../../../research/qwen4/deep256_single_study.py). No paging or throttle counter changed; the serving generation was unchanged.

On the early slice the selector and unconditional K512 dispatched identical math. Small differences between those columns cannot be attributed to more favorable reuse. The next comparison needs worker-local history versus fixed K512 on the 13-worker pool, including wider work, synchronization and concurrent GPU load. No model quality, latency or token-throughput result follows from this microbenchmark. See [procedure](../../../research/qwen4/README.md).

| Private evidence | SHA-256 |
|---|---|
| Selected schedule | `addfa4843c166c1f4c3a78763fdc2b074bc0fd6e51beacea4e43e382364e5ce0` |
| Sealed build | `faa0755c75aa9965c927fb532031d7f06b74ac3d202a230da2af12cb663340ee` |
| Complete instrument frames | `b2836a111019fca49152a72ca9c26f9e3b38e83d94ad6f9bee6d139af4f1ba69` |
| Replayed decision | `fde0e3fc060492301d3d13a21e07df9ba2fe74f1366f974fdcf9a59303c39dbf` |
