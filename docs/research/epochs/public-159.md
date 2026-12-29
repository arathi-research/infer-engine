# Public 159 · Cold writes began before the worker was ready

[Issue #159](https://github.com/arathi-research/infer-engine/issues/159) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/6e80b6dbd839f82ad8bd8f4a87eefed99e4db4ab) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52574876470)

**Retain.** All 2,814 outbound pages landed in one observed B1 startup interval. The user slice accounts for 2,328, but its child partition is incomplete. Keep the prior run unsafe and untimed.

## Where the counters moved

| Arm and phase | Direction | Host pages | System slice | User slice | Unresolved within user slice |
| --- | --- | --- | --- | --- | --- |
| B1, between bind and ready | out | 2814 | 486 | 2328 | 2328 |
| B1, after ready during grading | in | 1 | 0 | 1 | 0 |

The full-backing B1 worker was already bound but had not reported readiness. The continuous resource stream brackets the entire write increase in **one** interval, not 2,814 separate events. The later single page-in balances to a different child of the application slice, not the measured worker. There was no movement inside the phase scans or outside the matching resource intervals. Neither resident-complement start nor B2 had a positive gap. All four workers had zero observed swap.

## What the evidence does not say

The host and top-level slices balance exactly in both directions. The release-side cut did not establish the full roster under the user slice: a required path alone is not proof of sibling enumeration. Stop there rather than crediting a service or subtracting unrelated counters. The zero-unexplained-pages screen **fails**. Even the system total is a slice count, not a process identification. This places pressure during cold load; it does not identify a particular allocation or establish that a huge-page hint caused it. No model requests, worker changes, throughput claims or deployment.

## Reproduction

Run [`deep256_paging_locality.study`](../../../research/qwen4/deep256_paging_locality.py) on the original private directory for [public 138](public-138.md). Reopen the pinned receipts, not an inferred schedule or new run. The focused local checks passed (30 tests); portable CI also passed on the measured revision.

- Public 138 plan SHA-256: `57a9b38c5032873bc6c308f420380dcda0967d163395a08bda87005dfe3c171a`
- Public 138 journal SHA-256: `c9dc1b5503672ef775862b0e0cedcc93a0bd66a37b4971149e2ba02a4dee60a6`
- Public 138 evidence SHA-256: `30aa90e21d4d42177734b6cc5bfc2fa1f34774df90ce5cb018608c44072570b8`
- Owner-bound phase SHA-256: `5eb2475ab4b39d4a4d398b02da03417a91401f77925cda133f98a2559e0e7629`
- Phase file SHA-256: `3252a49abd9f0ba093a10347f2eb785d8f6b269c16043e1a4a692df4c953254b`
- Aggregate SHA-256: `8e77672b828e185602ba5a533a98c608f94beda855f54692fc79d3f2614ed9bb`
