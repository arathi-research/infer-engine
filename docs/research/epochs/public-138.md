# Public 138 · Native full expert backing on the 3090

[Issue #138](https://github.com/arathi-research/infer-engine/issues/138) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/7bdb23d964b445bbcda3f1652201790ff487f8af) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52555497954)

**Blocked.** The full 16.25 GiB arena loaded twice, but lost 19 GPU slots and one stock solve per comparison. Host paging stopped qualification; stock returned and timing is inadmissible.

## Hard stop, verified return

**Unsafe, restored, no second reservation.** All four workers finished. Between A1 release and B1 readiness, Linux recorded **2,814 outbound 4 KiB pages** (10.99 MiB). The balanced top-level cut attributed 2,328 to the user slice and 486 to the system slice. One inbound page during B1 grading was outside the worker. No other movement was seen across 15 scans and 14 gaps. Continuous host counters independently reconciled the same totals. All four fresh cgroups reported zero swap occupancy, zero page-ins/outs and zero OOM events. This distinguishes system-wide activity during allocation from model pages being swapped, not the exact process or root cause.

The controller marks any outbound paging unsafe even below the separate continuous observer's burst and sustained limits. The ordinary reader rejected the reservation. There is no decision file, no clean timing, and no authority to retry. The [post-stop reader](https://github.com/arathi-research/infer-engine/commit/45538e6bcfd13061a60886abe2bef24caaa7fba4) is downstream of that outcome and accepts only this complete, restored, immutable stop. It cannot change the measured executable or journal, issue a ticket, award timing or qualify a candidate.

## Controlled change

After [capacity](public-129.md) and [input integrity](public-134.md) passed, use the same pinned Qwen4 256K binary, model, profile, 13-worker pool, K8/V4, MTP and RAM PLE policy. Run A1/B1/B2/A2 as fresh processes. A is stock, B removes only `--resident-experts` to request the built-in all-RAM arena. Each start runs warm-up, the 22 uncached [public 89](public-89.md) writers and the terminal tool. No long seed. Do not mix [fixed-route replay](public-136.md) with runtime work.

| Start | Requested backing | Loaded GiB | Pinned | CPU prefill | Async | Hits | Lookups | Offloaded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | complement | 10.16 | True | on | not armed | 1,853,521 | 1,861,440 | 0 |
| B1 | arena | 16.25 | True | on | armed only | 1,948,490 | 1,956,800 | 0 |
| B2 | arena | 16.25 | True | on | armed only | 1,950,343 | 1,958,720 | 0 |
| A2 | complement | 10.16 | True | on | not armed | 1,852,215 | 1,859,840 | 0 |

Each B reported a whole pinned 16.25 GiB allocation, not mapped fallback. The automatic asynchronous selector was armed; no trial or retention was recorded. No expert offloads. The loader requested transparent huge pages after explicit huge pages were unavailable; that is not proof of actual huge-page coverage. Despite identical CLI cache policy, the arena **lost 19 GPU expert slots** versus both controls. Native startup and suffix-draft counts therefore do not support matched work.

| Start | Requests | GPU slots | Drafts accepted / offered | Suffix offered | Samples | Worker peak GiB | Host available min GiB | GPU free min MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 24 | 9398 | 4,444 / 4,655 | 3,192 | 62 | 15.69 | 41.81 | 1960 |
| B1 | 24 | 9379 | 4,994 / 5,404 | 4,693 | 55 | 21.17 | 36.28 | 1976 |
| B2 | 24 | 9379 | 5,002 / 5,412 | 4,738 | 57 | 21.16 | 36.20 | 1976 |
| A2 | 24 | 9398 | 4,516 / 4,736 | 4,037 | 62 | 15.75 | 41.76 | 1960 |

Worker peaks here are from the resource stream. Host available and GPU free are minima. Draft, lookup and acceptance counters include both bookends. Available memory stayed above 36 GiB; that did not by itself prevent reclaim.

## Output parity, not a quality ranking

| Start | Verified /22 | Repairs /16 | Transfer /6 | Input tokens | Generated tokens |
| --- | --- | --- | --- | --- | --- |
| A1 | 13 | 10 | 3 | 9,329 | 5,578 |
| B1 | 14 | 11 | 3 | 9,329 | 5,677 |
| B2 | 15 | 12 | 3 | 9,329 | 5,683 |
| A2 | 13 | 10 | 3 | 9,329 | 5,564 |

| Start pair | Answer Δ | Grade Δ | Work Δ | Draft Δ | Lost | Gained |
| --- | --- | --- | --- | --- | --- | --- |
| A2 vs A1 | 5 | 0 | 4 | 21 | 0 | 0 |
| B1 vs A1 | 7 | 4 | 5 | 23 | 1 | 2 |
| B1 vs A2 | 5 | 4 | 3 | 23 | 1 | 2 |
| B2 vs A1 | 9 | 5 | 7 | 23 | 1 | 3 |
| B2 vs A2 | 5 | 5 | 4 | 23 | 1 | 3 |

Count identity changes over 24 requests including both bookends; lost/gained refer to verified writers. Even stock changed five answers between starts. Each B lost one previously verified repair versus either A, despite larger total solve counts. Generated lengths, draft exposure, slot counts and answers all changed. No eligible bootstrap, faster-control rate ratio, TTFT, startup, decode rate or cost crossover. The preregistered bar was ≥5% more verified work per hour in both groups on both Bs above drift, paired lower ratio >1, ≤3% TTFT and startup regression, exact parity and clean handback. **Leave stock in place.**

## Isolation and return

[Admission](https://github.com/arathi-research/infer-engine/issues/138#issuecomment-8191032799) followed a separate stable 60-second preflight with no inbound or outbound paging. Both collectors were fenced and the public router closed for the bracket. One 900 s ticket (180 s reserved for recovery) finished **unsafe** after 199.485 s (22.2% of the reservation). [Stock handback](https://github.com/arathi-research/infer-engine/issues/138#issuecomment-8191181130): new worker and router generations, authenticated model lists, one idle 262,144-token slot with one GPU owner, seven services active, no live trial units. Neither the installed binary nor the default preset changed. No deployment or repeat reservation.

## Reproduction

Run [`deep256_arena_stop.read`](../../../research/qwen4/deep256_arena_stop.py) on the original private directory, keeping the first return value only. The reader pins 62 file digests, the canonical plan, journal and previous handback, and checks all releases including the router and collectors. The 96-request stop was collected on the measured draft above. The later offline diagnosis is not a replay of model execution. An independent replication requires a separately approved experiment; the original ticket is spent. 147 tests and both draft checks passed before collection. 172 focused tests passed after the stop reader was added. The ordinary reader rejected the actual unsafe ticket and the restricted census reconciled all 96 rows, four worker charges and both paging directions.

- Grant SHA-256: `437e41571724266e11601121bb313b32017f7c42a9372e1774a7e98db7b1afeb`
- Preflight SHA-256: `7168cba0b73f8d070e9663848177927e21a0ad0578a21f431e4103b34356f5c1`
- Build SHA-256: `b18f368aa8903a56611cc40a8e4489596c2349eec41c5680e74887680c67ab42`
- Canonical plan SHA-256: `57a9b38c5032873bc6c308f420380dcda0967d163395a08bda87005dfe3c171a`
- Journal SHA-256: `c9dc1b5503672ef775862b0e0cedcc93a0bd66a37b4971149e2ba02a4dee60a6`
- Evidence SHA-256: `30aa90e21d4d42177734b6cc5bfc2fa1f34774df90ce5cb018608c44072570b8`
- Verified handback SHA-256: `4c3e37e3f6be51640f6cf720a93f0a4c521891a90c084587b416e4e66a27a492`
- Phase evidence SHA-256: `5eb2475ab4b39d4a4d398b02da03417a91401f77925cda133f98a2559e0e7629`
- Aggregate SHA-256: `f1c313a571e1739d873d9a0981b64202a5a26ae1ddae38c26b68b45b84ae3ece`
