# Public 39 · Does minimum-one improve verified coding work?

[Registered protocol #39](https://github.com/arathi-research/infer-engine/issues/39) · [Native route capture](public-37.md) · [Placement screen](public-32.md)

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
