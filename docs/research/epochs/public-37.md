# Public 37 · Native layer routes on the coding panel

[Protocol #37](https://github.com/arathi-research/infer-engine/issues/37) · [Decision replay](public-35.md) · [Earlier placement window](public-32.md)

## Result · keep stock, test minimum-one separately

The host-planned worker logged **zero offloaded entries**. No individual
dispatch had seven distinct misses, the first count for which the integer
share at 38/256 is nonzero. Rounding alone explains the zero assignments
on this capture, even assuming every layer is eligible.

Minimum-one would assign **1,121 of 8,157 nonresident entries (13.74%)**
to PCIe, affecting all 22 writers. Both thresholds passed. Those entries
are **0.059% of all routed entries**, not 13.74% of inference time. The
extra work may cost more to transfer and synchronize than it saves on CPU.

| Distinct nonresident experts in one dispatch | Dispatches |
|---|---:|
| 0 | 38,999 |
| 1 | 4,855 |
| 2–6 | 986 |
| 7 or more | 0 |

| Offline policy | Nonresident groups assigned to PCIe | Weighted entries assigned to PCIe | Entries left on CPU |
|---|---:|---:|---:|
| CPU-only | 0 | 0 | 8,157 |
| Integer share | 0 | 0 | 8,157 |
| Minimum-one | 986 | 1,121 | 7,036 |

The 22 writers produced 1,112 logical windows, including nine split
windows, 44,840 dispatches, 5,971 verifier rows and 1,910,720 routed
entries. The native counters agree for every writer: 1,902,563 hits and
8,157 misses in total. The cache held 9,400 of 10,240 experts. The
worker logged a starting decode share of 0.15; the earlier 0.53 was a
link probe. The grading receipts recorded 13/22 verified responses,
not a matched quality comparison.

**Next experiment:** hold host planning, fraction and adaptive drafting
constant. Toggle only minimum-one, without the route dump. Require
observed GPU reads before interpreting verified solves per hour, latency
or quality. Compare against production separately if it wins. No live
minimum-one run, default change or speed claim in this epoch.

## Question

The earlier host-planned worker logged no PCIe offloads despite 7,817
nonresident writer entries. Distinct misses must coincide in **one layer
of one verification window** for the integer selector to choose anything.
Does rounding leave enough work for a minimum-one assignment to matter?
The earlier run has no layer dump, so this is a fresh observation, not a
reconstruction of those 7,817 entries.

## Fixed method

One untimed, private Qwen4 35B-A3B IQ4_XS worker, one 262,144-token slot,
K8V4, adaptive MTP4, 13 pool workers, automatic expert cache. Keep the
stock binary and arguments. Only disable device-only hit planning and
enable the private native route dump. Do not force the observed PCIe share.
Use seed 173, the same warm-up, 16 original and six transfer writers, four
independent transfer checks and one exact terminal tool call. No reuse,
thinking, retries, extra delimiter prompt or second worker.

Bind the seven startup cycles to the native startup log. Bound every
request with observed file lengths and the native output and draft counts.
Require ordered, complete 40-layer cycles, eight routes per verifier row,
no skipped tails, and agreement with independent per-writer native hit and
miss counters. Exclude the startup cycles, warm-up and tool; only an
unscored terminal tool suffix may remain in the native stdio buffer.
Seal the private dump on worker release. Run the [offline reader](../../../research/qwen4/README.md)
only after verified handback. Reconcile the sum of per-writer replays with
an independent pass over the exact contiguous writer byte range.

Compare CPU-only, integer share `floor(misses × 38 / 256)` and minimum-one
at the same fixed 0.15 share on identical routes. Minimum-one assigns the
last eligible group when there are two through six misses. Count the rows
using that expert, not just one distinct group. The replay assumes every
layer is eligible and no helpers or peers; actual offloads are separate.

**Screen:** consider a separate live trial only if the extra assignments
cover at least 5% of all nonresident writer entries **and** touch at least
six writers. This does not predict speed, quality or transfer cost.

## Reading the native layout

The first decoder rejected the seventh startup width before computing any
placement result. [Format finding](https://github.com/arathi-research/infer-engine/issues/37#issuecomment-8107211134):
`verify.cpp` splits a wide solo window into two groups. Each 12-row window
has two consecutive six-row dispatches per layer. `expert_source.cpp` makes
a separate rounding decision for each. Count one logical window for the
draft receipt but two decisions per layer; do not merge expert sets.
`generate.cpp` also reads the first 27 tokens of the 28-token warm prompt
through the verifier (12, 12, 3). The last token starts its width-one decode.
Require all of these widths in order, not a search for the first plausible
writer boundary. Only the offline decoder changed; the capture and screen
are unchanged.

## Limits

One idle-only window, 480 seconds including a 180-second recovery reserve.
Keep the existing boot, expiry, 5,400-second total and all prior charges.
Use the existing private router, ownership, paging, resource and drain
checks. A paging warning rejects the live window even if the sealed data
can support a descriptive offline count. No deployment or GPU retry.

## Evidence and handback

[Capture source](https://github.com/arathi-research/infer-engine/commit/98ffdc695820aa102b6462a762cfb82b9c3c21b5) · [Offline decoder](https://github.com/arathi-research/infer-engine/commit/ce0439599a0595157a55cd20cab3bf407c760767) · [Admission](https://github.com/arathi-research/infer-engine/issues/37#issuecomment-8107109628) · [Release](https://github.com/arathi-research/infer-engine/issues/37#issuecomment-8107155829)

The 24 requests have 25 independent file-length observations. The only
partial record was in the final unscored tool window. All writers were
complete. The sum of per-writer reports matched the standalone replay
over the contiguous writer bytes and a separate source-order recount.
Zero and full shares assigned zero and all 8,157 misses, respectively.
An incorrect digest or window count failed closed. Both historical
campaign reports and the three synthetic controls were unchanged.

One interruption used 88.775 s including recovery, bringing the original
charge to 1,388.044 of 5,400 s. No host paging in 89 samples, no worker
swap or OOM in 73 cgroup samples. Minimum free VRAM was 1,941 MiB;
minimum available RAM was 40.58 GiB. Both ten-sample drains passed.
The router and original 256K model returned in fresh generations.
Operator synchronization, API readiness, coordinator and monitoring passed.

Use the [read-only CLI](../../../research/qwen4/README.md#offline-decision-replay)
with the evidence and journal fingerprints below. For `routes`, use the
sealed writer slice with `--windows 1112 --source native --split12 --fraction 0.15`.
The dumps, private receipts, and local paths are not published.

| SHA-256 binding | Digest |
|---|---|
| Frozen plan | `594c6d5f95a99cae6b44e8b227c34fc9854511335fff996cb59cf0f17523f4f1` |
| Journal | `6fd10d9510961a053e08915d4895e5c6743265db8d7764f0b846bcfadb36a9ec` |
| Window evidence | `866fd962ca957220694db8830cbab638b6d1c533045f4fed204e0037c5ae5401` |
| Native dump | `70ef31cfaee8fcaf23bf211cf9745855357ffe4434d0c5153a2bb244ae71561b` |
| Writer slice | `7d0f973bc420c1768ab44db9323a7a050f7ba554d499743a8a80ee706e153a01` |
| Campaign report | `60bb25abf91d291344f60bca8d42c88de1bd8e05795f1f10d69e6a8218ee1249` |
| Writer replay at 0.15 | `31adeccbee99c0c4730e9917252629084fbcbad46b1c1f5291a3a3e2da7b187a` |
| Reproduction manifest | `a04f30166e6dd68cccde990d7edea01faf3c850fc99a9fb6b74651f4b0dba8b6` |
