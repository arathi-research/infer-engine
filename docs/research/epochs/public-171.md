# Public 171 · Draft work diverges from writer one

[Issue #171](https://github.com/arathi-research/infer-engine/issues/171) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/12e2ea0a97a5d5a2d9508562ea110ad69fa7042f) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52585912208)

**Retain.** With 9,379 GPU slots in every start, each of the four complement-to-arena comparisons differed on offers, acceptances and suffix counts for all 22 writers. Both repeated controls and repeated candidates also drifted.

## Matched by request, not by generation

| Capacity | Start | Writers observed | Offered | Accepted | Suffix offered | Output | Solved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Auto | A1 | 22 | 4633 | 4426 | 3192 | 5578 | 13 |
| Auto | B1 | 22 | 5374 | 4976 | 4682 | 5677 | 14 |
| Auto | B2 | 22 | 5382 | 4984 | 4724 | 5683 | 15 |
| Auto | A2 | 22 | 4710 | 4498 | 4032 | 5564 | 13 |
| Fixed | A1 | 22 | 4362 | 4144 | 3217 | 5611 | 16 |
| Fixed | B1 | 22 | 5174 | 4836 | 4513 | 5609 | 15 |
| Fixed | B2 | 22 | 5264 | 4901 | 4501 | 5608 | 14 |
| Fixed | A2 | 22 | 4652 | 4379 | 3572 | 5992 | 13 |

Observe all 176 writer calls from two separate brackets. A is the complement, B full backing. Auto is the stopped [public 138](public-138.md) comparison, with different slot counts. Fixed is [public 168](public-168.md), with 9,379 slots for both, and the arena hint skipped only on B. In each bracket the 22 cold writer identities, inputs and positions align; the two bookends are excluded. Native suffix counts are reconciled per request and against the aggregate. Suffix offers are part of the total, not a second total to add.

## Location of divergence

Each cell is **changed writer count / first changed writer (1-based)**. Grade includes public, independent, verified and verdict code; it is broader than a solve change. Lengths / finish includes prompt, output, cached and thought counts plus finish reason. Missing is absent native exposure, not a zero draft count.

| Capacity | Pair | Offers | Accepted | Suffix | Lengths / finish | Answer | Grade | Missing |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Auto | B1 → B2 | 7 / 9 | 5 / 10 | 6 / 10 | 3 / 10 | 4 / 10 | 1 / 10 | 0 |
| Auto | A1 → A2 | 20 / 2 | 17 / 2 | 19 / 2 | 4 / 2 | 5 / 2 | 0 / – | 0 |
| Auto | A1 → B1 | 21 / 2 | 22 / 1 | 22 / 1 | 5 / 1 | 7 / 1 | 4 / 1 | 0 |
| Auto | A1 → B2 | 21 / 2 | 22 / 1 | 22 / 1 | 7 / 1 | 9 / 1 | 5 / 1 | 0 |
| Auto | A2 → B1 | 21 / 2 | 22 / 1 | 22 / 1 | 3 / 1 | 5 / 1 | 4 / 1 | 0 |
| Auto | A2 → B2 | 21 / 2 | 22 / 1 | 22 / 1 | 4 / 1 | 5 / 1 | 5 / 1 | 0 |
| Fixed | B1 → B2 | 21 / 1 | 21 / 1 | 21 / 2 | 7 / 1 | 8 / 1 | 3 / 1 | 0 |
| Fixed | A1 → A2 | 19 / 1 | 16 / 1 | 17 / 2 | 6 / 1 | 8 / 1 | 5 / 1 | 0 |
| Fixed | A1 → B1 | 22 / 1 | 22 / 1 | 22 / 1 | 6 / 1 | 8 / 1 | 3 / 1 | 0 |
| Fixed | A1 → B2 | 22 / 1 | 22 / 1 | 22 / 1 | 8 / 1 | 9 / 1 | 4 / 5 | 0 |
| Fixed | A2 → B1 | 22 / 1 | 22 / 1 | 22 / 1 | 7 / 1 | 7 / 1 | 3 / 1 | 0 |
| Fixed | A2 → B2 | 22 / 1 | 22 / 1 | 22 / 1 | 8 / 1 | 9 / 1 | 5 / 1 | 0 |

Every fixed crossing has different answers and work on the first writer. But even A1 versus A2 differs in draft count, answer and grade at writer one; B1 versus B2 does too. Therefore neither the amount of RAM nor the original 19-slot difference alone explains the observations. These receipts do not identify which token or kernel first differed.

## Solve stability

| Capacity | Stable losses | Stable rescues | Unstable solves | All matched |
| --- | --- | --- | --- | --- |
| Auto | 1 | 2 | 1 | False |
| Fixed | 0 | 0 | 6 | False |

A stable loss requires both A starts verified and neither B start verified; a rescue is the reverse. Unstable means the verified status varies within at least one pair of repeated starts. The fixed bracket has no consistent winner and six unstable tasks. No speed comparison is admissible. Preserve the earlier unsafe classification and use an identical forced token sequence for any future kernel timing, separate from free generation quality. No new inference or deployment.

## Reproduction

Run [`deep256_draft_divergence.study`](../../../research/qwen4/deep256_draft_divergence.py) on the ordered original and matched private directories. Use the original sealed logs, not inferred splits from bracket totals. The focused local checks passed (31 tests); portable CI also passed on the measured revision.

- Public 138 plan SHA-256: `57a9b38c5032873bc6c308f420380dcda0967d163395a08bda87005dfe3c171a`
- Public 138 journal SHA-256: `c9dc1b5503672ef775862b0e0cedcc93a0bd66a37b4971149e2ba02a4dee60a6`
- Public 138 evidence SHA-256: `30aa90e21d4d42177734b6cc5bfc2fa1f34774df90ce5cb018608c44072570b8`
- Public 168 plan SHA-256: `b80a0cb4320c8a3f538ded259d7642c7ca13d0118eeb9f312c807c73934801ad`
- Public 168 journal SHA-256: `dd2678e18def729c131b0eff28a38bb940afa6bff77707841ac71602efc3aac6`
- Public 168 evidence SHA-256: `81714efcd7200f5468c4cbda64252f9ded31e3f1adbc941f3a6790414c78e3ff`
- Aggregate SHA-256: `0f51b6d6a7987d8b9518c82ac352759dcc598654f1836f67cf616f2fc2ed7bba`
