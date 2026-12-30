# Public 219 · Native first prediction with more GPU-resident experts

[Issue #219](https://github.com/arathi-research/infer-engine/issues/219) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/c0fca950d3f0050b80e3522099c6c519afde2b3c) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52822481989) · [Measurement lock](https://github.com/arathi-research/infer-engine/issues/219#issuecomment-8232056909) · [Reservation](https://github.com/arathi-research/infer-engine/issues/219#issuecomment-8232076745) · [Release](https://github.com/arathi-research/infer-engine/issues/219#issuecomment-8232237289)

**8,192 slots passed every registered research gate.** Against the faster 4,096-slot control, the slower candidate cut time to first prediction by 46.39% and reply time including checks by 44.56%. All 52 responses matched the reference, and all three distinct repairs passed primary and holdout checks. Advance this configuration to separate qualification. The live server is unchanged.

## What changed

Four fresh native processes ran in order A1, B1, B2, A2 on the same RTX 3090, i7-14700 and 64 GiB host. Each loaded the same Qwen4 35B-A3B IQ4_XS weights, static expert ranking and 262,144-token K8V4 session. Each used the full greedy head, 40 layers, 13 pinned CPU workers, verifier windows of at most eight tokens and the same verified 512 MiB RAM checkpoint policy. No batched prefill, speculation, adaptive placement or network server. Both arms measured the same host boundaries. Only the ranked expert prefix changed: 4,096 slots in A and 8,192 in B. Each slot holds one layer/expert pair, not a user session.

This used the exact [#217](public-217.md) repair workload, not its device checkpoint. Each arm saw 16 public files and 13 requests totaling 16,729 prompt tokens, with a combined 5,680-token output ceiling. One save and two sibling hits at each of three cuts made nine repair requests. The six useful hits skipped 3,264 of 13,545 input tokens. These were the same three tasks at each cut, not nine independent solves. All 747 visible output tokens per arm (603 on repairs), stop reasons, terminal IDs and commit/pending positions matched the frozen reference. Resets at ordinals 3 and 7, a revision-only miss at 11 and a return hit at 12 all passed.

## End-to-end result inside the worker

Times are sums in seconds. First prediction includes prompt work, reset and any checkpoint call. Reply includes first prediction and generation through the final fence. Charged reply adds the three measured check costs once per arm (0.604450434 s total). The checks ran once on the three distinct A1 answers after clean recovery, not on duplicates. Startup, tokenization, HTTP and queueing are outside these timers.

| Arm | First prediction | Post-first | Reply | Charged reply | Median request to first prediction | All 13 replies incl. controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | 57.6676 | 7.1015 | 64.7691 | 65.3735 | 7.9098 | 77.3352 |
| B1 | 30.7996 | 4.7092 | 35.5087 | 36.1132 | 4.2055 | 42.4497 |
| B2 | 30.9163 | 4.7240 | 35.6403 | 36.2447 | 4.2144 | 42.5967 |
| A2 | 58.2619 | 7.1466 | 65.4085 | 66.0129 | 7.9431 | 78.0237 |

A1 was faster than A2 on both registered metrics. The A spreads were 1.03% for first prediction and 0.98% for charged reply, below the 10% limit. B2 was slower than B1. Both B2 savings exceeded 5% and the corresponding absolute A spread. Both candidates also reduced CPU rows and dispatch time versus either A. All comparisons used integer nanoseconds before rounding. Counting three distinct solves but charging all nine requests gives 165.2 vs 298.0 verified repairs per hour on this repeated panel (1.80×), not a sustained or production throughput estimate. Two processes per setting do not establish tail latency or a confidence interval.

| Saved prefix | Uncached tokens across three requests | A1 first (s) | B2 first (s) | A1 reply (s) | B2 reply (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 4,499 | 25.1146 | 13.4592 | 27.4755 | 15.0367 |
| 384 | 3,747 | 21.1084 | 11.2811 | 23.4775 | 12.8549 |
| 1,240 | 2,035 | 11.4446 | 6.1760 | 13.8161 | 7.7486 |

Excluded control reply times in ordinal order 3 / 7 / 11 / 12 were 0.3602 / 0.3591 / 9.3916 / 2.4552 s for A1 and 0.2098 / 0.2108 / 5.1013 / 1.4346 s for B2. The revision miss recomputed the entire prompt without destroying the earlier checkpoint. The subsequent hit reused 1,240 tokens.

## Where the time went

Each nine-row panel consumed 1,287 prompt windows (1,281 width eight, three width seven, three width four), 51,480 layer callbacks and 3,289,920 token/expert routes. Both repetitions within a placement agreed on work counts. GPU-resident routes increased from 39.38% to 79.58%. CPU route rows fell from 1,994,419 to 671,680 and distinct CPU jobs summed across layer-windows fell from 1,175,701 to 394,914. A job can serve several tokens.

| First-prediction component (s) | A1 | B1 | B2 | A2 |
| --- | ---: | ---: | ---: | ---: |
| Expert dispatch | 41.9268 | 14.5347 | 14.5472 | 42.4568 |
| Waiting for layer work | 12.7704 | 13.2634 | 13.3520 | 12.8027 |
| Other verifier work | 2.3583 | 2.3884 | 2.4022 | 2.3797 |
| Commit calls | 0.2689 | 0.2719 | 0.2724 | 0.2692 |
| Reset | 0.0268 | 0.0268 | 0.0268 | 0.0267 |
| Checkpoint save and lookup | 0.3152 | 0.3131 | 0.3144 | 0.3255 |
| Other driver work | 0.0012 | 0.0013 | 0.0014 | 0.0012 |

Explicit pre-reset and checkpoint waits totaled 2.45–3.03 microseconds per arm and are additional to the rounded components above. The first three rows partition verifier wall time. Dispatch measures the host pool call; waiting measures time before a layer publishes work to the host. GPU execution can overlap the pool. Neither time measures pure kernel execution, GPU idle time or a recoverable stall. Other verifier work includes any lazy graph capture, staging and final synchronization. No timing-only CUDA fences were added inside a request.

A1 to B2 saved 27.380 s in dispatch while layer waits increased 0.582 s. The net saving before first prediction was 26.751 s. Post-first time fell another 2.377 s. Checkpoint cost barely changed. On B2, dispatch and waiting accounted for 47.05% and 43.19% of first-prediction time respectively.

## Safety and limits

The fixed slab grew from 6,656 to 13,312 MiB. The budget charged all 1,703,936 bytes per expert and reserved 512 MiB for lazy graphs. Both B processes projected 4,840 MiB free after reservations. Minimum observed free VRAM was 11,942 MiB in A and 5,286 MiB in B; minimum host memory available was 56.388 GiB. Each worker supplied a checked plan, two allocation readings and 13 request fences. There was no resizing. The 2,048 MiB placement target, 1,536 MiB hard floor and 8 GiB host floor held.

One admission, four completed workers, no interruption or retry. Across 333 observer samples and 251 worker-proof readings, no paging warning, swap in/out, reclaim violation or OOM was recorded. The reservation lasted 336.153 s against a 1,320 s cap including a 180 s recovery reserve. The original 256K model, public answer, new router and worker generations, both collectors and idle lane were independently verified. No picker policy, model or serving binary changed.

**Next:** use 8,192 as the native comparison point on all twelve distinct project repairs. Then test retrieval, memory and exact continuations at 32K, 128K and near 256K before a serving review. The largest prompt here was 1,567 tokens; allocating a 256K session does not demonstrate long-context accuracy. A later 9,350-slot experiment would cost another 1,882 MiB after page rounding and needs a fresh budget and matched answers. This run did not test that capacity or compare against the production Strata server.

## Reproduction

All three binaries matched byte-for-byte across two builds using eight pinned low-level archives. The native CPU and CLI checks, 300 targeted portable and 148 overlapping host tests passed. Four historical decisions replayed. Both real batches stopped at the first ungranted marker offline. Tokenizers matched on ten chat, three raw and fourteen project inputs. Independent checker controls covered twelve tasks, 49 primary and 36 holdout cases. All 28 external input identities matched the predecessor. [Offline replay](../../../research/qwen4/README.md#native-first-prediction--public-219) reproduced the sealed decision without grading again. Separate reconstruction from raw request records confirmed all component sums, route totals, controls and gates.

| Private evidence | SHA-256 |
| --- | --- |
| Native worker | `06ba258e6ad2bb606f4bf226762332e6bd3cf5054a1020500184801a9f1b9f0e` |
| Predecessor plan | `e34f9fb0876d071b4d045b572f28b755648a2fb6c4aa7386ef2d73dd3cb6685b` |
| Frozen plan | `a50704c992eca233d7f672945c19c5b81d616f4fa07ae7a9a017389abfc98241` |
| Panel file | `c6513805f5587d75690d71aff05502240c3e0731e1cf80cb69889e7cc32a29d2` |
| Answers and cursors | `b21d03a1e69e4a00be25b07dc90b3ec574df0c07c1cc27d6babe40e419a988d1` |
| Return proof | `0604d11bbccbb398181fec1239171c17ee9feef1fcf3e52e56d9f5d876d84fdc` |
| Metrics | `9f416c4e346b8962a4cf6d554536bac2c5e5ee3861303b7232266b250cd6032b` |
| Sealed decision | `750f4bb6f277065c842e0ab8c438c64b87cdefdfe76aadf802639c19f82aea3c` |
