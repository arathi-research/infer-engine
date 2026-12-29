# Public 167 · Dependency selection missed a hidden repair

[Issue #167](https://github.com/arathi-research/infer-engine/issues/167) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/a22e57d0e102cf5ae9747218474fbe1adef60109) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52581144352)

**Retain.** Full context verified 12/12 on both starts. Selected verified 11/12 with one additional silent miss in circulation; telemetry retained 6/6 at 13.9–16.0% more verified repairs/hour. Keep full context as the reference.

## Answer quality and charged work

| Project | Start | Route | Solved | Silent misses | Retries | In | Out | Verified/h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| library | S1 | full | 6 | 0 | 0 | 6301 | 560 | 4353.0 |
| library | S1 | selected | 5 | 1 | 0 | 2463 | 548 | 4690.7 |
| library | S1 | local | 2 | 0 | 0 | 1915 | 554 | 1928.9 |
| library | S2 | full | 6 | 0 | 0 | 6301 | 560 | 4505.0 |
| library | S2 | selected | 5 | 1 | 0 | 2463 | 548 | 4535.7 |
| library | S2 | local | 2 | 0 | 0 | 1915 | 559 | 1886.4 |
| telemetry | S1 | full | 6 | 0 | 0 | 4231 | 373 | 5548.6 |
| telemetry | S1 | selected | 6 | 0 | 0 | 1600 | 406 | 6319.1 |
| telemetry | S1 | local | 2 | 0 | 0 | 1231 | 411 | 2177.7 |
| telemetry | S2 | full | 6 | 0 | 0 | 4231 | 373 | 5544.0 |
| telemetry | S2 | selected | 6 | 0 | 0 | 1600 | 401 | 6428.7 |
| telemetry | S2 | local | 2 | 0 | 0 | 1231 | 406 | 2149.3 |
| regression | S1 | full | 1 | 0 | 1 | 11217 | 386 | 813.5 |
| regression | S2 | full | 1 | 0 | 1 | 11217 | 386 | 798.3 |

Each project has six distinct repairs. Full and selected get at most one retry with their **own** first answer and its public error. First-pass local-only has no retry; where selected is already local, the first answer is reused rather than submitted twice. Independent grading cannot change any dispatch. A silent miss passes the public check but fails the independent one. The separate historical regression stays full and passed 2/2 starts.

## Paired decisions

| Project | Selected | Full | Lost | Gained | New silent misses | Answers changed | Saved input | Rate change |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| library | S1 | S1 | 1 | 0 | 1 | 2 | 60.9% | +7.8% |
| library | S1 | S2 | 1 | 0 | 1 | 2 | 60.9% | +4.1% |
| library | S2 | S1 | 1 | 0 | 1 | 2 | 60.9% | +4.2% |
| library | S2 | S2 | 1 | 0 | 1 | 2 | 60.9% | +0.7% |
| telemetry | S1 | S1 | 0 | 0 | 0 | 1 | 62.2% | +13.9% |
| telemetry | S1 | S2 | 0 | 0 | 0 | 1 | 62.2% | +14.0% |
| telemetry | S2 | S1 | 0 | 0 | 0 | 1 | 62.2% | +15.9% |
| telemetry | S2 | S2 | 0 | 0 | 0 | 1 | 62.2% | +16.0% |

Across the eight project/start pairings, 4 failed the full gate. Each must preserve every verified full-context solution without a new silent miss, save at least 25% of actual input including retries, and raise verified repairs/hour by at least 10%. Two orderings of the same tasks are not independent samples. Rates charge the observed dispatch through verdict for every attempt, not the serial comparison wall time, startup or the surrounding control calls.

## Device observations

| Start | Cold calls | Slots | Worker peak GiB | Host available min GiB | VRAM free min MiB | Resource samples | Writer offers | Accepted | Suffix offered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 36 | 9398 | 15.693 | 41.760 | 1948 | 70 | 2429 | 2178 | 1525 |
| S2 | 36 | 9398 | 15.694 | 41.737 | 1946 | 70 | 2526 | 2206 | 1669 |

72 physical requests including the warm and tool bookends, with the pristine order reversed on the second fresh start. Matching bookends: True. Matching expert capacity: True. The independent host observer and 9 kernel boundaries agree: **0 pages in, 0 pages out** across 0 warning intervals. The maximum observed rolling change was 0 bytes. The worker samples recorded no swap or OOM; this does not exclude host activity outside their cgroups.

## Isolation and return

[Admission](https://github.com/arathi-research/infer-engine/issues/167#issuecomment-8194995718) followed a separate stable 60-second preflight with no inbound or outbound paging. Both collectors were fenced and the public router closed for the bracket. One 900 s ticket (180 s reserved for recovery) finished **completed** after 129.872 s (14.4% of the reservation). [Stock handback](https://github.com/arathi-research/infer-engine/issues/167#issuecomment-8195079301): new worker and router generations, authenticated model lists, one idle 262,144-token slot with one GPU owner, seven services active, no live trial units. Neither the installed binary nor the default preset changed. No deployment or repeat reservation.

## Decision

All four telemetry comparisons clear the per-project thresholds and all four library comparisons fail. Public checks accepted every full and selected project answer, so no feedback policy triggered for the missed project case. The sentinel required one full-feedback retry on each start. The speed and quality signals belong to the two small projects. A different project cannot be routed using these post-hoc labels. Do not select by default.

## Reproduction

Reopen the sealed project-window receipts on the measured revision through [`deep256_reclaim_review.read`](../../../research/qwen4/deep256_reclaim_review.py) and the [project score](../../../research/qwen4/deep256_project_score.py). Use the journal and plan identities below. Terminal decision matched the independent read-only replay. No new GPU run. The focused local checks passed (162 tests); portable CI also passed on the measured revision.

- Public 167 plan SHA-256: `fd67fbe484942755c52f62a48caccf735cab0bb09df366c90941bd30516e1ce3`
- Public 167 journal SHA-256: `10476cfa35e5714b6e70c4f52fe8e1cbab199218f996d2ac0f7bdc0662e5efd6`
- Public 167 evidence SHA-256: `4e72f46758af98ac18f9555c03b326eb7d3848b053874fc332cc5418892347f6`
- Boundaries SHA-256: `257f659e26288e1f507f2d505e2cf3b9090273d52bd7f433f277bbe4581d8d77`
- Build SHA-256: `11a71de4fdb788b019fcc2eb377bf2cc4ffb04e04e737b958196ae01ee3b26d8`
- Public 166 aggregate SHA-256: `0506a0e4b0c29900b88605636fe808dc6db0429e2b28c53fd88b6fd3767553bf`
- Aggregate SHA-256: `930aca7e93c3e19b7d2e0ea8f1f709cd6d601a1a681da76639c53fa421280e09`
