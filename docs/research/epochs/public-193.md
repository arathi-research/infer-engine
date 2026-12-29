# Public 193 · What was paging during native inference research?

[Issue #193](https://github.com/arathi-research/infer-engine/issues/193) · [Measured code](https://github.com/arathi-research/infer-engine/commit/72aff986b275cd6fbd5de691b002f3bf19038932) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52616978136)

**Retain the diagnostic and bounded-read change. Keep the 256K serving preset and the zero-paging timing rule.** A new burst came from the interactive terminal's cgroup, not the serving worker. The evidence does not retroactively identify the reader of the three pages in [#191](public-191.md) or the one in [#189](public-189.md).

## Live diagnosis, before changing the harness

A passive 135-second diagnostic captured 271 observations at half-second spacing during ordinary work. The host counters were unchanged across each individual scan. One pair of scans bracketed 60 swap-ins (240 KiB). The root cgroup and the terminal leaf both gained 60; the serving leaf gained zero. Do not sum parent and child counters. There were no swap-outs, OOM kills, direct or background page scans or anonymous/file page steals over the observation.

The active OMP coordinator's process generation gained 104 major faults and its `VmSwap` fell by 236 KiB in that interval. This is strong evidence for touching old swapped pages, **not** a one-to-one mapping between faults, PIDs and disk reads. Tasks entered the group during the interval and a major fault can also be file-backed. Neither a new memory shortage nor a particular past eviction is established.

## What changed

- The existing zero limit for **new** swap charges now persists for the terminal holder service family. A fresh holder received `memory.swap.max=0`; two similarly named controls retained `max`. The existing holder, picker and monitoring retained their process generations. No global swap changes, cache flushes on model files, process restarts or changes to the deployment repository. The active service already had the limit, so this is not a before/after comparison of two swap policies.
- Native smoke diagnostics now fence terminal counters against the same baseline, samples and final host read used by the guard, including the return. Report unknown on sample skew, changed group identity, counter rollback or an unbalanced delta. Only a stable, unambiguous task match can add a correlated class, never a per-process page count. No page is subtracted from the timing veto.
- Native preflight still verifies every byte and checks file identity before and after the read. Inputs of 64 MiB or larger use bounded positional reads with [RWF_DONTCACHE](https://man7.org/linux/man-pages/man2/preadv2.2.html), a Linux 6.14+ hint. An unsupported filesystem fails the preflight rather than silently reverting to cache-filling reads. The two GGUF inputs alone total 29.28 GiB. Cache churn is an avoidable exposure, not a proven cause of past eviction.

## Same-byte control on the data filesystem

One buffered / hinted / buffered comparison on three independent disposable files. Each contained 64 copies of the byte sequence `00..ff` repeated to 1 MiB, plus the first 113 bytes. Sync and discard **only that new scratch file’s** cache before warming the first MiB. Count residency with `mincore` immediately before and after each full SHA-256 pass, without touching mapped data. This measures page residency, not physical I/O or elapsed time.

| Verification | Already-hot pages preserved | Additional resident pages |
|---|---:|---:|
| Buffered A1 | 256/256 | 16,129 |
| Hinted B | 256/256 | 0 |
| Buffered A2 | 256/256 | 16,129 |

All three digests were `52f90ac860d19614e34220ba4abfff2400b004102c9459812584211e1fd540b5`. This includes the short final page. The kernel honored the hint on this filesystem and sample; it is not a guarantee of cold-cache behavior on every system or at full model scale. No real model inputs were evicted or hashed for this check.

## Residual reads and mitigation

The new trace covered 135.006 seconds including those checks and ordinary terminal activity. All 135 intervals reconciled (largest gap 1.004 s). **759 host reads, all charged to the terminal, zero outside and zero unknown.** All occurred in one interval. The only task there with both a major-fault rise and a swap decrease was the persistent research Python process: +483 major faults, −3,244 KiB `VmSwap`. There were no swap-outs, direct or background scans, page steals or OOM kills. The guard correctly reported a warning. A timing result on this window would be invalid.

After that trace the affected Python interpreter prefaulted its own pages outside any measurement. The first attempt stopped on a guard marker. The final pass excluded [guard entries](https://docs.kernel.org/admin-guide/mm/pagemap.html); all five remained intact. The interpreter went from 7,092 KiB swapped at trace end to zero by `VmSwap`, `smaps_rollup` and page flags. No process memory was copied.

The [operator helper](https://github.com/arathi-research/infer-engine/commit/b245e14552148e983b6e48f6f37d3d6d0385c0c7) is separate from the measured code. It targets only existing swapped, non-guard pages of private writable anonymous mappings in up to two already identified OMP processes. It verifies user, boot, PID generation, executable and protected cgroup identity; no PID discovery or automatic warmup. Preview found 142,664 KiB eligible across two live sessions, not all necessarily absent from RAM. An unprivileged remote attempt was denied. An ordinary user can preview via `python3 -I -S research/qwen4/warm_coordinator.py WITNESS` on a host with a private generation manifest. `--apply` requires a separately authorized one-shot `CAP_SYS_NICE` process under that same user. Do not run as root, grant a permanent capability, or warm during a trial. `MADV_WILLNEED` is asynchronous: compare scope swap charge minus `swapcached` and subsequent `pswpin`, not just `VmSwap` or the syscall return.

A separate 75-second ordinary-activity observation after the interpreter warmup covered 151 scans. The interpreter stayed at zero swap and had no further major faults. **Two more host pages came in**, both charged to the terminal. An OMP process lost 4 KiB of `VmSwap` without a coincident major-fault rise; do not infer ownership. Again no swap-outs, reclaim or OOM. This is not a clean benchmark window, nor are the intervals matched workloads for comparing rates.

## Decision and checks

Retain the diagnostics and small-file result, not a timing qualification. The guard still rejects even one swap-in. A future benchmark requires fresh authorization, clean counters across the full window, and a verified return. No previous trial was rerun. No GPU work, serving change, or inference speed claim.

149 focused checks passed (104 portable guard/native, 40 host window and data-root, 5 data-root script checks). A kernel self-test accepted 1,027 separate regions across two calls without changing sentinels. A stale second generation was rejected before the first hint. The eight deployed files matched the sealed release; the 256K serving preset and both monitoring services retained their identities. Raw per-process observations, local operator manifests and unit names stay private.
