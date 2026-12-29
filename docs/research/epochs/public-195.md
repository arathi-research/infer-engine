# Public 195 · Can closed loader files fund a clean native trial?

**Blocked before admission. No GPU reservation or interruption.** [Issue #195](https://github.com/arathi-research/infer-engine/issues/195) · [Frozen source](https://github.com/arathi-research/infer-engine/commit/d22fec952d89e84ea2bffaf200f6657881f6be8c) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52621873494)

The 256K serving process was active throughout. The preparation freed about 931 MiB without changing either mapped weight footprint, but that was not a durable reserve under continued long-context use. Neither previous ticket was reopened. No latency, throughput, solve count or timing comparison is available.

## What failed and what changed

[The initial preparation](https://github.com/arathi-research/infer-engine/commit/9ed1c31e12ff64ec87a952a9f0a55632b743cfe5) stopped after its first 256 MiB zero-swappiness terminal reclaim. The kernel reclaimed 65,767 pages and the live worker lost resident pages from one of its two model mappings. That mapping was about 86 MiB smaller than in the earlier census; the exact per-step change was not recorded. No swap-out or service stop. A cgroup charge is not exclusive ownership of the file cache. **Removed group reclaim**, not the mapping guard.

The revised method checks the sealed file stamps and excludes open descriptors and mapped inodes of the live process. The only candidates are two retired native binaries and the dense loader source, which the active process has already copied. No advice on a GGUF, global cache operation or service-policy change. Both GGUF resident byte counts were verified after each file. The loader source stayed cold across full rehashing, so any future startup cost must include that cache state.

| File-specific preparation | Before | After |
|---|---:|---:|
| Immediately free RAM | 1,275.7 MiB | 2,208.8 MiB |
| First weight mapping | 16,222.1 MiB | 16,222.1 MiB |
| Second weight mapping | 10,964.3 MiB | 10,964.3 MiB |

## Controls and outcome

Bound all 30 inputs, the native CLI, both previous dispositions and the [#191](public-191.md) independent handback. Same 40-layer IQ4_XS pack, 262,144-token capacity, K8V4, 4,096 slots, 13 workers, no draft, original four short cases including reset and length control. Required a quiet five seconds with at least 2 GiB immediately free and 16 GiB available, unchanged paging and reclaim counters, and the full host/worker and post-return vetoes. A single clean run would be descriptive, not a speedup.

1. A real request acquired the serving switch lock during input attestation. Deferred before the attempt. A separate 45-second observation counted 13 production requests, one host swap-in, no swap-out and free memory varying from 1,959 to 2,672 MiB at the endpoints. Completed-request history lags running clients.
2. The deferred admission waited for the live lock and revalidated all inputs. The physical reserve gate then failed. No exact failing sample was saved. The next host reading was 1,834 MiB immediately free despite over 33 GiB available. No further admission on this ticket.

No attempt marker, journal, collector pause, private arm, generation or decision. Charged **0 of 420 seconds**. Same stock owner, router, two collectors, authenticated API, idle lane, one GPU process, one 256K slot, and eight sealed deployment files verified. 186 focused tests passed plus the offline pinned Nsight check.

| Private proof | SHA-256 |
|---|---|
| Frozen plan, canonical | `1a697fd6ee4efce02710b9004afa18091967643877abdaef7c9204662806c284` |
| File preparation | `01b1a80437421ac0981f93a00c9011f598e1b02806b4d2e4e71c80ff400c0e70` |
| Native binary | `04f0106bee80caf0ecda74fb0004156b8fdcc90b4a71c19f652a16cd62641eb1` |
| Post-refusal health | `869c4ed0fc73594ab3807c08520dba5202852d38cf9795a73304b26fde9fcdbf` |
