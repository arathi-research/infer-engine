# Public 168 · Equal capacity and no paging, but unequal work

[Issue #168](https://github.com/arathi-research/infer-engine/issues/168) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/d923621f7801fc025ffbdee55159826edea6275a) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52582677434)

**Retain.** The 16.25 GiB full arena ran twice without host paging or offloads. Four starts confirmed 9,379 GPU slots each. Even the controls differed on three solves, so this is not evidence that the larger RAM layout is faster.

## Matched placement

| Start | Backing | Pinned GiB (rounded) | Slots | Cache hits | Lookups | Hit rate | Offloads | Prefill share | Native match | Adaptive trial |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | complement | 10.19 | 9379 | 1867431 | 1875840 | 99.552% | 0 | on | True | False |
| B1 | arena | 16.25 | 9379 | 1906166 | 1913920 | 99.595% | 0 | on | True | False |
| B2 | arena | 16.25 | 9379 | 1915969 | 1923520 | 99.607% | 0 | on | True | False |
| A2 | complement | 10.19 | 9379 | 2005307 | 2015040 | 99.517% | 0 | on | True | False |

Use the [public 165](public-165.md) pair. A pins the resident complement and B pins the full expert payload, skipping the allocator's huge-page request for B only. The native summaries and effective configurations establish both requested layouts, with no fallback. GPU slots and the 2,048 MiB reserve setting are matched. The B selector could probe asynchronous mode, but neither trial actually entered that path. The default pool, 256K configuration and model are unchanged. Cache counters cover all requests, not a standardized amount of work.

## Resource and draft observations

| Start | Cold calls | Slots | Worker peak GiB | Host available min GiB | VRAM free min MiB | Resource samples | Writer offers | Accepted | Suffix offered |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 24 | 9379 | 15.722 | 41.704 | 1990 | 64 | 4362 | 4144 | 3217 |
| B1 | 24 | 9379 | 21.207 | 36.016 | 1976 | 59 | 5174 | 4836 | 4513 |
| B2 | 24 | 9379 | 21.207 | 36.092 | 1976 | 58 | 5264 | 4901 | 4501 |
| A2 | 24 | 9379 | 15.772 | 41.726 | 1990 | 67 | 4652 | 4379 | 3572 |

The independent host observer and 15 kernel boundaries agree: **0 pages in, 0 pages out** across 0 warning intervals. The maximum observed rolling change was 0 bytes. The worker samples recorded no swap or OOM; this does not exclude host activity outside their cgroups. Full backing used roughly 5.4–5.5 GiB more peak worker memory. This joint configuration and host state differ from [public 138](public-138.md); it does not prove that the local opt-out caused the difference in paging, or that huge pages are globally off.

## Quality and eligibility

| Start | Repair /16 | Transfer /6 | Verified /22 | Prompt | Output | Holdout passed | Skip hint |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 12 | 4 | 16 | 9329 | 5611 | 2/4 | False |
| B1 | 12 | 3 | 15 | 9329 | 5609 | 2/4 | True |
| B2 | 11 | 3 | 14 | 9329 | 5608 | 1/4 | True |
| A2 | 10 | 3 | 13 | 9329 | 5992 | 2/4 | False |

| Comparison | Answers changed | Grades changed | Work changed | Drafts changed | Solves lost | Solves gained |
| --- | --- | --- | --- | --- | --- | --- |
| A1 to A2 | 8 | 5 | 6 | 21 | 3 | 0 |
| A1 to B1 | 8 | 3 | 6 | 23 | 2 | 1 |
| A1 to B2 | 9 | 4 | 8 | 23 | 3 | 1 |
| A2 to B1 | 7 | 3 | 7 | 23 | 0 | 2 |
| A2 to B2 | 9 | 5 | 8 | 23 | 1 | 2 |

Changes include both control calls for a total of 24 requests per start; solves count the 22 writers. Counts are directional, not net. The two A starts alone disagree on eight answers and three solves. Neither a similar output total nor an identical input total establishes matched generation.

| Capacity match | Native placement | Suffix totals | Per-call suffix | Answer / grade / work parity | Timing eligible | Promote |
| --- | --- | --- | --- | --- | --- | --- |
| True | True | False | False | False | False | False |

All 96 calls completed, but both the total and per-request suffix exposure changed. No timing, throughput, TTFT, startup gain or promotion is admissible. Keep the existing default. Subsequent comparisons should replay the same token trace before testing a new placement claim.

## Isolation and return

[Admission](https://github.com/arathi-research/infer-engine/issues/168#issuecomment-8195233525) followed a separate stable 60-second preflight with no inbound or outbound paging. Both collectors were fenced and the public router closed for the bracket. One 900 s ticket (180 s reserved for recovery) finished **completed** after 205.197 s (22.8% of the reservation). [Stock handback](https://github.com/arathi-research/infer-engine/issues/168#issuecomment-8195340443): new worker and router generations, authenticated model lists, one idle 262,144-token slot with one GPU owner, seven services active, no live trial units. Neither the installed binary nor the default preset changed. No deployment or repeat reservation.

## Reproduction

Reopen the original matched-window receipts with the measured revision’s [`deep256_reclaim_review.read`](../../../research/qwen4/deep256_reclaim_review.py) and [matched controller](../../../research/qwen4/deep256_campaign_matched.py). The sealed terminal decision matched an independent replay. Do not reissue the ticket. The focused local checks passed (152 tests); portable CI also passed on the measured revision.

- Public 168 plan SHA-256: `b80a0cb4320c8a3f538ded259d7642c7ca13d0118eeb9f312c807c73934801ad`
- Public 168 journal SHA-256: `dd2678e18def729c131b0eff28a38bb940afa6bff77707841ac71602efc3aac6`
- Public 168 evidence SHA-256: `81714efcd7200f5468c4cbda64252f9ded31e3f1adbc941f3a6790414c78e3ff`
- Boundaries SHA-256: `f6137f0a9f3244a45b52324924c8d3340d5d9392e28d6b602390647f878b157d`
- Build SHA-256: `0fbdca7c3b7613a3ea9bd07066b3f0be54c9be7e81b309c96dff0a117800dc3c`
- Public 165 aggregate SHA-256: `d254c6aba3ffa166abacd0718c0f05c84052160119b2e3518515d6f8e3e5c3ea`
- Aggregate SHA-256: `6bafe690d4b7700cdeab57a207a067ae72d42d424893d33754e78210f2a4dd9d`
