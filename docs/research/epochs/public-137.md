# Public 137 · Short-first repairs on a harder mirrored panel

[Issue #137](https://github.com/arathi-research/infer-engine/issues/137) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/6dbc3677b9f3e39079624c8cfa42acb1df5cfae3) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52553519855)

**Blocked.** One restore-phase page-in invalidated timing. Fresh preserved all eager solves on the new tasks, but lost the historical repair once. Insurance recovered it without adding a fresh solve.

## The primary decision

Retain eager as the reference. On both mirrored starts the fresh short route solved 9/12 new repairs, preserved every eager solve by identity against either start, and saved at least 25.6% of billed inputs in each domain. But the previously lost repair failed again on S2, and dispatch produced no fallback exposures against a minimum of three across starts. The additional retry recovered the regression without solving another new task. On settlement it cost three more calls per start and broke the 25% input target. No route qualifies for use.

The reservation was rejected for **one 4 KiB host page-in**, zero outbound pages. The [phase analysis](../../../research/qwen4/deep256_revision_phases.py) placed that movement in the final stock **restore** gap, reconciled to the system slice, not to an identified process. Neither live-worker interval showed a page-in. The whole-window rule still applies: no rate, startup, first-token, verdict or latency result; no reconstructed exception, second ticket or deployment. No service decision was written. Independent post-return verification recovered complete non-timing ledgers for both starts.

## Fixed comparison

Use the unchanged 256K stock MTP worker twice. Reverse task and initial strategy order between starts, with warm-up and terminal tool controls. The 12 new tasks are the two [frozen six-repair groups](public-130.md); report the [prior lost repair](public-131.md) separately. Eager sends full context first and revises once on a public failure. Fresh sends short first, then a pristine full request on public failure. Insured reuses that observed path and adds one feedback revision only if the pristine full answer also fails publicly. Independent grades and the [extra public probe](public-133.md) never control escalation. No caching or checkpoint reuse. Physical ledgers contained 38 and 42 writer calls, not the sum of overlapping routes, plus two bookends per start.

Solved requires both checks where applicable. Silent means public pass and independent failure at the final answer. Escalated counts first public failures. Bill every observed writer attempt on that route, not warm-up, tools or other paths.

| Group | Start | Route | Solved | Silent | Escalated | Calls | Inputs | Outputs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dispatch | S1 | eager | 6 | 0 | 0 | 6 | 12,452 | 997 |
| dispatch | S1 | fresh | 6 | 0 | 0 | 6 | 2,042 | 993 |
| dispatch | S1 | insured | 6 | 0 | 0 | 6 | 2,042 | 993 |
| dispatch | S2 | eager | 6 | 0 | 0 | 6 | 12,452 | 992 |
| dispatch | S2 | fresh | 6 | 0 | 0 | 6 | 2,042 | 993 |
| dispatch | S2 | insured | 6 | 0 | 0 | 6 | 2,042 | 993 |
| settlement | S1 | eager | 3 | 0 | 3 | 9 | 34,638 | 2,723 |
| settlement | S1 | fresh | 3 | 0 | 5 | 11 | 22,026 | 3,241 |
| settlement | S1 | insured | 3 | 0 | 5 | 14 | 34,380 | 4,231 |
| settlement | S2 | eager | 2 | 0 | 4 | 10 | 38,593 | 2,986 |
| settlement | S2 | fresh | 3 | 0 | 6 | 12 | 25,768 | 3,552 |
| settlement | S2 | insured | 3 | 0 | 6 | 15 | 38,088 | 4,494 |
| regression | S1 | eager | 1 | 0 | 1 | 2 | 11,217 | 386 |
| regression | S1 | fresh | 1 | 0 | 0 | 1 | 336 | 192 |
| regression | S1 | insured | 1 | 0 | 0 | 1 | 336 | 192 |
| regression | S2 | eager | 1 | 0 | 1 | 2 | 11,217 | 388 |
| regression | S2 | fresh | 0 | 0 | 1 | 2 | 5,830 | 370 |
| regression | S2 | insured | 1 | 0 | 1 | 3 | 11,553 | 568 |

## Paired decisions

Compare each start to **both** eager starts. Lost and gained count distinct repair identities within each six-task group; saved is a fraction of actual eager inputs including feedback. A negative saving means more input. No pooled treatment of repeated tasks as new evidence.

| Group | Start | Route | Lost vs S1 | Gained vs S1 | Saved vs S1 | Lost vs S2 | Gained vs S2 | Saved vs S2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dispatch | S1 | fresh | 0 | 0 | 83.6% | 0 | 0 | 83.6% |
| dispatch | S1 | insured | 0 | 0 | 83.6% | 0 | 0 | 83.6% |
| dispatch | S2 | fresh | 0 | 0 | 83.6% | 0 | 0 | 83.6% |
| dispatch | S2 | insured | 0 | 0 | 83.6% | 0 | 0 | 83.6% |
| settlement | S1 | fresh | 0 | 0 | 36.4% | 0 | 1 | 42.9% |
| settlement | S1 | insured | 0 | 0 | 0.7% | 0 | 1 | 10.9% |
| settlement | S2 | fresh | 0 | 0 | 25.6% | 0 | 1 | 33.2% |
| settlement | S2 | insured | 0 | 0 | -10.0% | 0 | 1 | 1.3% |

A live win would additionally require ≥10% higher verified throughput per domain and start with no matched loss, ≥25% input savings, the exposure floor, preserved regression and a clean return. The eager route itself lost one settlement solve across starts. Fresh was stable on the new solved sets but not the regression. Do not extrapolate these small samples to general coding performance.

## Native and resource checks

| Start | Requests | GPU slots | Drafts accepted / offered | Suffix offered | Samples | Worker peak GiB | Host available min GiB | GPU free min MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 | 40 | 9398 | 7,981 / 8,590 | 7,251 | 144 | 15.70 | 41.72 | 1946 |
| S2 | 44 | 9398 | 9,068 / 9,942 | 8,369 | 162 | 15.76 | 41.71 | 1946 |

Warm and terminal controls matched, GPU capacity was unchanged, and the stock native request and draft counts reconciled. These are sample extrema, not RAM reservation sizes.

## Isolation and return

[Admission](https://github.com/arathi-research/infer-engine/issues/137#issuecomment-8190719812) followed a separate stable 60-second preflight with no inbound or outbound paging. Both collectors were fenced and the public router closed for the bracket. One 900 s ticket (180 s reserved for recovery) finished **rejected** after 213.051 s (23.7% of the reservation). [Stock handback](https://github.com/arathi-research/infer-engine/issues/137#issuecomment-8190841633): new worker and router generations, authenticated model lists, one idle 262,144-token slot with one GPU owner, seven services active, no live trial units. Neither the installed binary nor the default preset changed. No deployment or repeat reservation.

## Reproduction

Use the [public 137 driver](../../../research/qwen4/deep256_campaign_hard.py) as the study argument to [`deep256_dual_window.read`](../../../research/qwen4/deep256_dual_window.py) with the original private directory, canonical plan and journal hashes below. It authenticates the admission inputs, reservation, original worker, router, collector return, cgroups, responses and native logs. For clean reservations it must reconstruct the exact recorded decision; a rejected bracket requires the separate bounded inbound-warning proof and cannot authorize timing. The hashes identify private evidence, not a way to recreate unshared generations.

The measurement was the checked draft's `build`, `freeze`, `execute` protocol after [public 113](public-113.md). Only one ticket is allowed per issue; do not delete, renew or reissue it. An independent replication needs its own plan, prior return and authorization. The private aggregate additionally includes the [phase-fence reconstruction](../../../research/qwen4/deep256_revision_phases.py) and the request counts shown above. 134 focused tests and both draft checks passed. Verified both released workers, the standalone non-timing replay of 84 requests, phase evidence and original stock recovery.

- Grant SHA-256: `2b6df287525ab091c397dea14ccb9698977ee0cd5eb30f61f48fc58138859ca7`
- Preflight SHA-256: `db7002738c2f36911b64b5d6b4f823672c748c636d8ed99828fb7db2cf8a3fe2`
- Build SHA-256: `17c46edfc520cdd34d175e18831a46d751b24662a1c4cb9ac22a73b6edd90208`
- Canonical plan SHA-256: `88f78076f5771dc307e2b6ee927287c88b22ebe2a93dc8c45e0d31d8e775262c`
- Journal SHA-256: `a0b041f6550a04800e14b811101d5723d151f45bfa1f4916d32fd1a5e8ea734a`
- Evidence SHA-256: `76994c9b525a6efd89b1c31d56956bcb9824535ebabbb073383b4c4aa8521e93`
- Verified handback SHA-256: `1a6737388b6df13f8efddf019bc2601337ce43fc1dd3bcad1646dbb5f75c2117`
- Phase evidence SHA-256: `96a88085ca437d3249152aa3d3fcece14c2b385102f51c4284f83296c497691f`
- Aggregate SHA-256: `4be47a4b2f5059199fc0e499123e4bec5ef58059792aecbd1a1180cfc7e5f035`
