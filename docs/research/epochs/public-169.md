# Public 169 · Low free RAM without observed reclaim

[Issue #169](https://github.com/arathi-research/infer-engine/issues/169) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/4dadea5104c0c4ffa44e628a0e780a1bebb48956) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52584468483)

**Retain.** At the first full-arena ready boundary Linux had 1.207 GiB free but 36.029 GiB available. Both new windows had zero page-ins, page-outs, direct or background reclaim, compaction stalls and measured memory pressure.

## Host counters

| Window | In | Out | Direct scans | Direct steals | Background scans | Background steals | Compaction stalls | THP allocated | Some µs | Full µs | Min available GiB | Min free GiB | Min large free GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| passive | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 42.025 | 7.287 | 6.119 |
| project | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 41.677 | 6.851 | 5.977 |
| matched | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 36.029 | 1.207 | 0.092 |

The passive minute is the independent [public 161](public-161.md) observation, not an arm or either admission minute. In and out count pages; the scan and steal columns are whole-host `/proc/vmstat` changes for direct reclaim and kswapd. Stalls are `compact_stall`; the THP column is `thp_fault_alloc`. Some/full report changes in memory PSI totals. These are counts, not rates. The minima above are kernel-boundary samples, not the higher-frequency resource stream.

## Where the memory went

| Window | Start | Interval ending | Available GiB | Free GiB | Free ≥2 MiB GiB | AnonHugePages GiB |
| --- | --- | --- | --- | --- | --- | --- |
| project | stock | drain | 57.836 | 23.039 | 15.482 | 0.000 |
| project | S1 | startup | 41.795 | 6.973 | 6.012 | 0.000 |
| project | S1 | graded | 41.866 | 7.044 | 5.996 | 0.000 |
| project | S1 | release | 57.821 | 23.021 | 15.404 | 0.000 |
| project | S2 | startup | 41.829 | 7.005 | 6.004 | 0.000 |
| project | S2 | graded | 41.834 | 7.010 | 5.994 | 0.000 |
| project | S2 | release | 57.822 | 23.020 | 15.336 | 0.000 |
| project | stock | restore | 41.677 | 6.851 | 5.977 | 0.000 |
| matched | stock | drain | 57.894 | 23.075 | 15.254 | 0.000 |
| matched | A1 | startup | 41.825 | 6.982 | 5.918 | 0.000 |
| matched | A1 | graded | 41.866 | 7.022 | 5.898 | 0.000 |
| matched | A1 | release | 57.827 | 23.005 | 15.176 | 0.000 |
| matched | B1 | startup | 36.029 | 1.207 | 0.092 | 0.000 |
| matched | B1 | graded | 36.220 | 1.397 | 0.156 | 0.000 |
| matched | B1 | release | 57.834 | 23.009 | 16.129 | 0.000 |
| matched | B2 | startup | 36.226 | 1.400 | 0.520 | 0.000 |
| matched | B2 | graded | 36.259 | 1.433 | 0.422 | 0.000 |
| matched | B2 | release | 57.871 | 23.045 | 16.150 | 0.000 |
| matched | A2 | startup | 41.761 | 6.911 | 6.061 | 0.000 |
| matched | A2 | graded | 41.800 | 6.949 | 6.018 | 0.000 |
| matched | A2 | release | 57.860 | 23.031 | 16.047 | 0.000 |
| matched | stock | restore | 41.702 | 6.849 | 5.998 | 0.000 |

The post-drain observation matters: after releasing the prior owner there were about 23 GiB free before each candidate load. At B1 ready only 94 MiB remained in already free Normal-zone blocks of at least 2 MiB. This count cannot tell us physical allocations inside a pinned mapping. The full backing consumed much more free headroom without triggering observable reclaim here. That is different from concluding it is either faster or safe under unrelated load.

## Reconciliation

In **every** one of the eight project and fourteen matched intervals, all paging, direct and background scan/steal, compaction stall and huge-page fault allocation deltas were zero, as were both PSI changes. No counted movement inside any of the 24 kernel sweeps. Cgroup fences, kernel reads and the independent window observer reconcile on each boot-stable run; sampled worker swap was zero. Startup ends at ready; graded covers generation plus grading. Each release and the final handback are separate. No resets or omitted intervals.

The earlier [public 138 stop](public-138.md) remains unsafe. This is a different pair and host state; it does not isolate a THP effect. No timing inference, live requests or operational change.

## Reproduction

Run [`deep256_reclaim_phases.study`](../../../research/qwen4/deep256_reclaim_phases.py) on the ordered private directories for [public 161](public-161.md), [167](public-167.md) and [168](public-168.md). Read only the original receipts. The focused local checks passed (34 tests); portable CI also passed on the measured revision.

- Public 161 aggregate SHA-256: `94dc8157c34fd0101e035eb37c062cbd61442a8016343ab440554f6e5f971331`
- Public 167 plan SHA-256: `fd67fbe484942755c52f62a48caccf735cab0bb09df366c90941bd30516e1ce3`
- Public 167 journal SHA-256: `10476cfa35e5714b6e70c4f52fe8e1cbab199218f996d2ac0f7bdc0662e5efd6`
- Public 167 evidence SHA-256: `4e72f46758af98ac18f9555c03b326eb7d3848b053874fc332cc5418892347f6`
- Public 168 plan SHA-256: `b80a0cb4320c8a3f538ded259d7642c7ca13d0118eeb9f312c807c73934801ad`
- Public 168 journal SHA-256: `dd2678e18def729c131b0eff28a38bb940afa6bff77707841ac71602efc3aac6`
- Public 168 evidence SHA-256: `81714efcd7200f5468c4cbda64252f9ded31e3f1adbc941f3a6790414c78e3ff`
- Public 167 boundaries SHA-256: `257f659e26288e1f507f2d505e2cf3b9090273d52bd7f433f277bbe4581d8d77`
- Public 168 boundaries SHA-256: `f6137f0a9f3244a45b52324924c8d3340d5d9392e28d6b602390647f878b157d`
- Aggregate SHA-256: `e2f1f0dc56b67e4ddd67edca800fd53748d9f319fce1d17df8874eb2b7e3f149`
