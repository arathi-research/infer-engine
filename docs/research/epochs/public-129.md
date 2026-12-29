# Public 129 · Full expert RAM headroom

[Issue #129](https://github.com/arathi-research/infer-engine/issues/129) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/0c1e08d898cbd7a7610660ff7236da4ecde00beb) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52546938256)

**Retain.** The 16.25 GiB arena replaces 10.16 GiB of pinned copies. Even charging it entirely on top of stock plus 2 GiB transient left 23.38 GiB available in the tighter projection.

## Host charge, not free memory as a speed target

Reopened the two original 256K IQ4_XS solo starts from [public 113](public-113.md) via the rejection-only reader. Both had 9,398 GPU expert slots, **not** 9,398 GPU-only experts. Of the 10,240 layer–expert pairs, 842 were outside the GPU and 5,558 more had host copies for lending during prompt processing. That puts 6,400 payloads in the locked complement. Each occupies 1,703,936 bytes. Keeping all 3,840 remaining blobs would add 6,543,114,240 bytes (6.09 GiB).

The native 10.16 GiB rounded banner agrees with this count. The approximately 10.7 GiB PLE table was explicitly **not locked** and the token embedding was mapped. Neither is another guaranteed source of headroom. Do not count page-cache bytes twice.

## Bracketing the risk

| Start | Stock peak GiB | Available GiB | Free VRAM MiB | Incremental peak / available GiB | No-credit peak / available GiB |
| --- | --- | --- | --- | --- | --- |
| S1 | 15.76 | 41.628 | 1950 | 23.854 / 33.534 | 34.010 / 23.378 |
| S2 | 15.696 | 41.784 | 1952 | 23.790 / 33.690 | 33.946 / 23.534 |

For each start use the higher peak of the two cgroup journals and the lower of native and observed free VRAM. S2’s worker sampler saw 256 KiB above the resource sampler peak. The extrema are independent, not a simultaneous sample or a statistical interval. Incremental replaces only the verified locked complement. No-credit adds the entire arena to stock. Both include another 2 GiB for transient use. Neither increases the GPU allowance. Both clear the 53 GiB charge ceiling, 8 GiB minimum available host RAM and 1,536 MiB minimum GPU reserve; both workers recorded zero swap.

## Decision

Retain the original profile. The capacity prerequisite for [the private arena test](https://github.com/arathi-research/infer-engine/issues/138) passes. A fresh idle-owner check, exact model layout and loader witness are still mandatory. The prior 4 KiB system swap-in disqualified that timing window; this estimate does not change it. No live workload, reservation, API generation or deployment. This comparison cannot determine throughput, latency, output quality or the safety of a future run.

## Reproduction

Call [arena_envelope.study](../../../research/qwen4/deep256_arena_envelope.py) on the sealed public 113 root. Serialize sorted, two-space UTF-8 JSON with a terminal newline. The reader binds the rejected return plus each newly consumed log and worker stream. The focused local checks passed (15 tests); portable CI also passed on the measured revision.

- Prior journal SHA-256: `1ea6009a8bbb95acaee9606d1e4a84464c828b26eac5160822a6cc09ea59f0c0`
- Prior plan SHA-256: `956af702649c6963bffbf0462d283847f7fed4483afa8d4cad8c5293a4d13bc0`
- Prior evidence SHA-256: `dff50496e5a39a90648daa2f6b06ea26c26af8a7f81c3d28f95b50f3b45c6244`
- Aggregate SHA-256: `bdf32ab61fa063f19b495c3bf9dfdc12bab8017da6ce9866df0a3b7c84dcb5d7`
