# Public 142 · Resident charges versus GPU expert capacity

[Issue #142](https://github.com/arathi-research/infer-engine/issues/142) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/b57671c70e86abd817963e1677571a852842b8c0) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52560210788)

**Retain.** Full backing added 5.41–5.48 GiB of measured worker charge and left at least 36.20 GiB available. Each candidate held 19 fewer GPU experts, so the memory comparison failed the equal-capacity screen.

## What was measured

Use the immutable [public 138 stop](public-138.md), four complete arms in physical order A1/B1/B2/A2. Verify each worker’s original generation, swap and event counters through release. Use the `memory.current` worker records at bind, ready, panel end and before stop, plus all monitor ticks. Independently consider the whole-resource stream. The combined peak is the larger observed maximum, **not** an unsampled high-water mark. Charges include any file pages billed to that cgroup. No separate file/RSS decomposition was captured, so neither the peak nor its change can be equated to page-locked payload.

| Start | Bind | Ready | Panel end | Pre-stop | Worker peak | Resource peak | Combined peak | Swap bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 0.002 | 15.683 | 15.688 | 15.688 | 15.689 | 15.689 | 15.689 | 0 |
| B1 | 0.005 | 21.164 | 21.165 | 21.164 | 21.165 | 21.165 | 21.165 | 0 |
| B2 | 0.002 | 21.156 | 21.156 | 21.156 | 21.157 | 21.157 | 21.157 | 0 |
| A2 | 0.003 | 15.742 | 15.748 | 15.748 | 15.748 | 15.749 | 15.749 | 0 |

Charges are GiB except the last column. The four time spans below show tick count / peak GiB; a dash is no such tick, not zero memory. Ready is the post-load boundary, not a global RAM reading.

| Start | Worker n | Resource n | Pre-bind | Loading | Panel + grading | After panel | Host min GiB | GPU min MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 66 | 62 | 0 / — | 18 / 15.683 | 43 / 15.689 | 1 / 15.688 | 41.805 | 1960 |
| B1 | 59 | 55 | 0 / — | 12 / 21.164 | 42 / 21.165 | 1 / 21.165 | 36.284 | 1976 |
| B2 | 61 | 57 | 0 / — | 13 / 20.396 | 43 / 21.157 | 1 / 21.156 | 36.201 | 1976 |
| A2 | 66 | 62 | 0 / — | 18 / 15.742 | 43 / 15.748 | 1 / 15.748 | 41.764 | 1960 |

## Each full worker versus each control

| Candidate − reference | Ready GiB | Peak GiB | Backing GiB | Host GiB | Free GPU MiB | Slots | Expert MiB | Within 8 GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B1 vs A1 | +5.481 | +5.476 | +6.090 | -5.522 | 16 | -19 | -30.875 | True |
| B1 vs A2 | +5.421 | +5.416 | +6.090 | -5.480 | 16 | -19 | -30.875 | True |
| B2 vs A1 | +5.472 | +5.468 | +6.090 | -5.604 | 16 | -19 | -30.875 | True |
| B2 vs A2 | +5.413 | +5.409 | +6.090 | -5.562 | 16 | -19 | -30.875 | True |

The A workers loaded mapped, pinned complements reported as 10.16 GiB; B registered the full 16.25 GiB, matching 10,240 blobs × 1,703,936 bytes. The native amounts are rounded to hundredths of a GiB. Keep host `MemAvailable`, cgroup charges and GPU free memory separate. The additional ready charge ranged from 5.41 to 5.48 GiB and the additional peak charge from 5.41 to 5.48 GiB, within the 8 GiB limit in each pairing. Both candidates stayed above 36 GiB host available and 1,536 MiB free VRAM, below 53 GiB of worker charge and showed zero worker swap. These are worker-local checks, not permission to override a host-level stop.

## Why the cache sizes matter

On this host both stock logs reported 17.24 GiB free when auto-sizing, both arena logs 17.21 GiB. The printed allowances were the same: 2,048 MiB reserve, 72 MiB for the draft head, 256 MiB after cache. Stock allocated 9,398 expert slots, B 9,379. Nineteen fewer payloads represent 30.875 MiB **less** GPU expert capacity, not an unexplained 30.875 MiB allocation or net device-memory saving. Extra free VRAM after loading is not necessarily a win when fewer experts fit. The logs do not identify the exact allocation behind the earlier free-memory difference.

**Decision:** the full backing did fit on these two starts but missed the equal-slot requirement in every crossing. Reconcile startup paging separately before considering fixed-capacity controls, rather than reducing the live reserve. The outbound host stop still stands. No timing, repeat run or deployment.

## Reproduction

Run [`deep256_arena_residency.study`](../../../research/qwen4/deep256_arena_residency.py) on the original private public 138 directory. The [input reader](../../../research/qwen4/deep256_dual_inputs.py) checks the source plan, journal and evidence against their frozen pins. This is an offline comparison, not another reservation. No timing is authorized. Request the retained worker stream from the authenticated stopped-bracket reader. The auto-sizing figures are the original rounded cache banners from the hashed engine logs. The focused local checks passed (35 tests); portable CI also passed on the measured revision.

- Source plan SHA-256: `57a9b38c5032873bc6c308f420380dcda0967d163395a08bda87005dfe3c171a`
- Source journal SHA-256: `c9dc1b5503672ef775862b0e0cedcc93a0bd66a37b4971149e2ba02a4dee60a6`
- Source evidence SHA-256: `30aa90e21d4d42177734b6cc5bfc2fa1f34774df90ce5cb018608c44072570b8`
- Aggregate SHA-256: `18353975df22c343fca53e4d9639dacb240173e1918b561802dfea93e3f9f7a9`
