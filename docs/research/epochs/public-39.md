# Public 39 · Does minimum-one improve verified coding work?

[Registered protocol #39](https://github.com/arathi-research/infer-engine/issues/39) · [Native route capture](public-37.md) · [Placement screen](public-32.md)

## Result · blocked before the first candidate writer

**Keep stock.** Minimum-one moved work to the GPU, but B1 failed the
exact `OK` check. Its uncached 28-token request ended normally (`stop`).
The reply did not match after trimming whitespace. The error receipt
retains counts, not rejected text. A1 completed, B1 ran only its warm-up,
and neither B2 nor A2 started. No paired rate, confidence interval,
quality comparison, GPU retry or deployment.

| Native warm-up decode | A1 integer | B1 minimum-one |
|---|---:|---:|
| Output tokens | 2 | 3 |
| Drafts accepted / offered | 0 / 3 | 0 / 6 |
| Routed entries | 1,600 | 2,880 |
| VRAM hits | 1,442 | 2,604 |
| Nonresident entries | 158 | 276 |
| CPU pool / GPU reads | 158 / 0 | 208 / 68 |

GPU reads bypass the lookup counter. B1 reported 2,812 lookups, not
2,880. The 68 reads account for 24.64% of its misses and 2.36% of its
decode routes. They cannot count toward the six-writer gate. The starts
generated different amounts of work, so neither the hit percentages nor
the raw number of misses measure the effect on speed.

### What the control establishes

A1 verified 13/22 repairs (10/16 original, 3/6 transfer). One of four
independent checks passed. All writers together recorded 1,871,680 routes,
1,863,959 hits, 7,721 pool misses and **zero GPU reads of misses**. Both
starts had 9,400 slots for 10,240 experts and a 10.15 GiB mapped pinned
complement. The monitor recorded no host paging.

A1 alone took 21.514 s including grading and the tool, or 2,175 verified
jobs/hour on this panel. Median first token was 204 ms; p95 time to verdict
was 1.467 s. Native writer decode was 402.3 tokens/s over 5,611 output
tokens; 4,540 of 4,778 draft tokens were accepted. These are isolated
control diagnostics, not production throughput or a candidate benchmark.

### Why the short check matters

The control warm-up missed on 9.875% of routes versus 0.413% for the
coding writers, about **24 times as often**. The earlier capture had the
same warm-up request, response digest, hit count and decode route count as
A1. Replaying only that earlier request gives a second view of where
minimum-one could change execution:

| Earlier #37 slice | Nonresident entries | Integer assignments | Minimum-one assignments |
|---|---:|---:|---:|
| First 27 prompt tokens through the verifier | 843 | 1 | 188 |
| Decode (last prompt token and speculative window) | 158 | 0 | 38 |

These are **planned** assignments on #37, not observed B1 transfers.
The native counter starts after the prompt windows. It cannot say whether
the first difference arose in prompt processing or decode. B1 has no
per-layer dump or logits. The first useful follow-up is a correctness
check on the same forced token sequence, separating prompt from decode and
comparing the first divergent logits before running more coding panels.

## Comparison

The earlier capture found no dispatch with the seven distinct misses needed
for one integer assignment. Minimum-one would have moved 1,121 of 8,157
nonresident entries. These are planned assignments, not evidence that the GPU
read those entries or that the CPU was on the critical path.

Use four fresh workers in order **A1 / B1 / B2 / A2**. All use host hit
planning (`STRATA_VERIFY_DEVICE_HITS=0`) and a fixed `--pcie-frac 0.15`.
The integer rule takes the floor of `distinct misses × 38 / 256`. Only B sets
`STRATA_PCIE_MIN1=1`, asking for one eligible group when that count is zero
and there are at least two misses. No route dump, trace or profiling.

**A is not production.** An explicit fraction skips both the startup link
probe and later refinement. Require identical automatic profile capacity,
13 pool workers, mapped pinned RAM and default CPU prefill. The startup log
reports the 3,072-token limit. The eight-token expert width follows from the
pinned unprobed default, not a measured link rule. Keep the same installed
Strata binary, Qwen4 35B-A3B IQ4_XS, Dec 7 MTP4, adaptive drafting, suffix
lookup, minimum p 0.5, K8V4 and a single 262,144-token slot.

## Measurement and stopping rules

One warm-up, 16 original and six transfer repairs, four independent checks
and an exact terminal tool per worker. Greedy seed 173, 768 tokens per
writer, no reasoning, reuse or retries. Include failed cases, grading and
the tool in elapsed wall time. This short workload does not qualify 256K
reliability or compare either policy with the deployed planner.

1. Bind all 24 native receipts. For each writer, `lookups + offloaded` must
   equal `(output + offered drafts − accepted drafts) × 320`. The GPU reads
   bypass the lookup counter. Nonresident entries are `lookups + offloaded −
   hits`. Count writers only. Both controls must have misses and no offloads.
   Each B must offload at least 5% of its misses across at least six writers.
   Stop on the first invalid arm, without a retry.
2. Compare each B with both controls. Require repeatable answers and verdicts
   within each recipe, no lost solves, six shared original solves and at most
   3% unchanged-work regression across at least six matched writers. A speed
   lead requires equal output signatures, at least 5% more verified jobs/hour
   than the faster control, a gain beyond control drift and a paired 95%
   lower bound above parity. Resample whole tasks 10,000 times, charging
   fixed costs once and reselecting the faster control each draw. Reject
   median first-token or wall regressions above 3%. A separate quality lead
   needs two additional solves at 85% or more of the faster rate. Require both
   replicas. Neither outcome authorizes deployment.
3. One idle-only window under the existing boot, expiry and cumulative
   5,400-second ceiling. Allow 780 seconds including a 180-second recovery
   reserve. Require at least 1,536 MiB free VRAM and 8 GiB available RAM,
   no worker swap or OOM, verified drains and fresh stock serving. A paging
   warning invalidates the comparison. No second window.

## Evidence and recovery

[Measurement source](https://github.com/arathi-research/infer-engine/commit/90e178978bd0808fa9edfa277a2c7041e71af7f4) · [Offline reader](https://github.com/arathi-research/infer-engine/commit/467c24f48f5a1ea463e722ef8d7b126baf1310c8) · [Reservation](https://github.com/arathi-research/infer-engine/issues/39#issuecomment-8107873708) · [Release](https://github.com/arathi-research/infer-engine/issues/39#issuecomment-8107927528)

One interruption lasted 113.155 s including recovery, bringing the original
charge to 1,501.199 of 5,400 s. The 114 host samples had a maximum gap
below 1.002 s. No worker swap or OOM in 103 cgroup samples. Minimum free
VRAM 1,941 MiB; available RAM at least 40.61 GiB; peak worker cgroup below
26.15 GiB. Three ten-sample drains passed. Fresh stock 256K serving and
router generations, idle API, operator synchronization, coordinator and
monitoring were verified after release.

Use [campaign replay](../../../research/qwen4/README.md#offline-decision-replay)
with the evidence and journal fingerprints. A rejected warm-up has no
completed panel, final attestation or score. The reader checks the actual
launch and drain, binds the single invalid-output event to native counters
and keeps it separate from A1. Altered evidence and journal hashes fail.
The post-run reader change did not change the measured source or permit
another attempt.

For the additional offline counts, take half-open byte ranges `[38738,74775)`
and `[74775,84584)` from the authenticated #37 dump. Replay the two slices
with `--source native --fraction 0.15 --split12` and `--windows 3` and
`--windows 2` respectively. The prompt widths are 12, 12, 3 and the decode
widths are 1, 4. A separate count in routing order agreed with both reports.

| SHA-256 binding | Digest |
|---|---|
| Frozen plan | `41cf588a0a3490cfb9ee1a5f782d755ec315a21c108bc033041cabd268dcab71` |
| Journal | `2ab5561fa3e505a8e64845e75780644332850a012d9575f65db8091b4c5552db` |
| Window evidence | `6593e0781f95c3c8a0e4c2d96ca7636957c126bb387741c3c09f4e15fbd78f77` |
| Campaign report | `2b581f0b4f3e92139f21900c0133e9b395d3b023e95f95552e47ff58ba2bdb69` |
| Earlier prompt slice | `4c10659f5a76391888b7677f8511d6119eb0ad72b23c765dcce8a3c99a132bf7` |
| Earlier decode slice | `408626feb4e0a3178358b915ef3f281ff5a2598a52d6a0755407189b7e2e7a9a` |
| Reproduction manifest | `8d11bec510240379de3771c14f11a18ba2d4729988002885775a6e9d4861e1e7` |
