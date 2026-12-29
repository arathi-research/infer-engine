# Public 136 · Recompute adaptive admissions with full RAM backing

[Issue #136](https://github.com/arathi-research/infer-engine/issues/136) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/404a0fe0a80825910eecc1e3bbe04bb397f779d3) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52552818938)

**Retain.** The fixed blocking selector produced identical placement and CPU work with 44.7% and 24.1% less staged payload. The automatic arena schedule is still a live question.

## Blocking-path counterfactual

Reopen the original [public 49](public-49.md) witness. Authenticate the event and route streams, reconstruct the original 9,400-slot map, pin mask, usage and 6,398 backed experts, then replay both selectors from the same state on all 24 requests. Verify original dispatch and CPU work per request, staging and landing counts across the trace. Keep the 1.5× gain test, 96-pair limit, native tie order, binary32 arithmetic and two-window delay. The alternative starts with RAM backing for 10,240 experts (16.25 GiB), so a victim can be overwritten without copying it back. Recompute selection and admissions, **not** just the byte charge from [public 132](public-132.md).

| Group | Windows | Stock rounds | Arena rounds | Trimmed | Choice diffs | Admit diffs | Map diffs | End diffs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Warm-up | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 16 writers | 758 | 190 | 190 | 0 | 0 | 0 | 0 | 0 |
| 6 writers | 327 | 81 | 81 | 0 | 0 | 0 | 0 | 0 |
| Terminal tool | 8 | 2 | 2 | 0 | 0 | 0 | 0 | 0 |

Map diffs count windows with a different slot assignment. End diffs count mismatched request boundaries. Pending at the end: 0 stock, 0 full. Charge staged blobs even where a later landing is outside the trace. No PCIe expert offloads. A transfer is one 1,703,936-byte expert payload per direction, not a hardware counter.

| Group | Policy | CPU jobs | CPU rows | Upload MiB | Return MiB | Both MiB | Reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Warm-up | Stock | 109 | 154 | 0.000 | 0.000 | 0.000 | — |
| Warm-up | Arena | 109 | 154 | 0.000 | 0.000 | 0.000 | — |
| 16 writers | Stock | 5,847 | 6,775 | 1,893.125 | 1,529.125 | 3,422.250 | — |
| 16 writers | Arena | 5,847 | 6,775 | 1,893.125 | 0.000 | 1,893.125 | 44.7% |
| 6 writers | Stock | 778 | 815 | 138.125 | 43.875 | 182.000 | — |
| 6 writers | Arena | 778 | 815 | 138.125 | 0.000 | 138.125 | 24.1% |
| Terminal tool | Stock | 79 | 108 | 17.875 | 4.875 | 22.750 | — |
| Terminal tool | Arena | 79 | 108 | 17.875 | 0.000 | 17.875 | 21.4% |

## Interpretation

Require identical blocking placement including bookends and, in both writer groups, no more uploads, CPU work or offloads and ≥10% fewer payload bytes. **Pass** for this replay. The linked binary can automatically try asynchronous copy-in under full backing; its timing-based trial, selector and launch schedule cannot be inferred from stock events. Startup placement and later generation may also change. Do not equate this with the native default, PCIe time or end-to-end speed. No worker, GPU reservation, policy change or deployment.

## Reproduction

Run [`deep256_arena_schedule.study`](../../../research/qwen4/deep256_arena_schedule.py) on the sealed public 49 trace with a fresh private build directory. It compiles the [C++20 replay](../../../research/qwen4/deep256_arena_schedule.cpp) with fast math and contraction disabled. Both build and replay are CPU-only inside an isolated namespace. 8 targeted tests passed. The checked C++20 replay reconciled all 24 native requests including warm-up and terminal tool, with integrity checks before and after execution.

- Original plan SHA-256: `b891c332322c9a9d04a1a8fab81468cbf7b019947ca6cfcd752870317c2fa64e`
- Journal SHA-256: `d00eca1dc06d74d34d11a3841708299944797b81adba83cdfb9cee3ff2e62291`
- Evidence SHA-256: `35024c8f1944c1d9b1db1765980071c5d58a10f55e9aeb932a2f18a8417d918e`
- Events SHA-256: `7234e9d9de39a5d3be9d6d57161ea7f278039d54878ecb78570d5d0d63284cad`
- Routes SHA-256: `4e3a3d23c36d3730da4f9b29a14cec44f1c25bd80ff66682e7768fa13b8ef1c9`
- Replay executable SHA-256: `cf5d7bbeeb59a6ebcc948e75ad0b8951c1c988c8c63c70a8085b9fb5550b259f`
- Aggregate SHA-256: `7ce5885ee6c5e1d4e6e5d01635a3b543c9d327dd8402f412ba49c45a79b11c07`
