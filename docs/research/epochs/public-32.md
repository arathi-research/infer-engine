# Public epoch 32 · CPU and PCIe placement of decode misses

[Registered protocol](https://github.com/arathi-research/infer-engine/issues/32) · [Scheduling screen](public-31.md) · [Harness](../../../research/qwen4/deep256_campaign_policy.py)

## Result · blocked, no GPU miss reads

The native split **changed the planner but transferred no nonresident decode work**. Both completed workers emitted all 24 request summaries and all 24 hit counters. B1's effective environment disabled on-device hit planning and its log showed a 0.15 starting PCIe share, not actual GPU reads. The registered exposure check rejected B1. B2 and A2 never started. No combination, retry or deployment. Keep stock.

| Start | Verified / 22 | Original + transfer | Independent / 4 | Writer routes | VRAM hits | Pool misses | GPU reads of misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 stock | 14 | 11 + 3 | 1 | 1,869,760 | 1,862,171 | 7,589 | 0 |
| B1 native split | 15 | 12 + 3 | 2 | 1,885,120 | 1,877,303 | 7,817 | 0 |

A route is a token–expert entry, not a unique expert. The independent checks are a subset of the tasks. Both workers read 9,329 writer prompt tokens with no reuse and used both draft sources. Answers changed for `deferred-wall`, `bracket-metric`, `picker-availability` and `first-writer-latency`. Only `picker-availability` changed verdict, passing on B1. Both missed `utf8-clipping`, `deferred-wall`, `subtree-deltas`, `first-writer-latency`, `dock_windows`, `assign_booths` and `shipment_route`. There is no replication or demonstrated GPU offload to support attributing the extra solve to placement.

### Why 15% can produce zero transfers

Both starts measured a 19.3 GB/s link. Stock reset the probe's 0.53 fraction to zero. B1 started at 0.15 after taking the 13-worker pool into account. No later fraction change was logged. Both retained the 9,400-slot profile out of 10,240 experts, a mapped pinned cache complement, and prefill limits of 3,072 tokens per chunk and eight tokens per expert.

At the [Strata build pin](../../../research/qwen4/deep256_build.sh#L23) `3c7556d8b940b6547927767161afed78926ca7e6`, `engine/src/program/generate.cpp:21579` converts 0.15 to 38/256. The dispatcher (`engine/src/core/expert_source.cpp:5616`) applies this to **distinct misses in one layer of one verification window**. The default policy (`engine/include/strata/core/expert_source.hpp:507`) takes the integer part: one through six distinct misses select zero, seven select one. Neither the optional learned balancer nor minimum-one rule was enabled. Tail skipping was off.

That threshold is a plausible explanation, not a measured histogram. The native receipt (`engine/src/program/generate.cpp:23914`) aggregates entries over a request. It cannot establish the largest distinct miss group or each group's staging eligibility. The next useful evidence is a separate, untimed `STRATA_ROUTE_DUMP` capture with host planning. Replay per-layer counts offline under both the integer rule and `STRATA_PCIE_MIN1` before considering another live test. The latter can select one at two misses, not one at every miss. Neither setting is a recommendation for serving.

### Recovery and evidence

A single 4 KiB host page-in during B1 also invalidated timing. Zero host swap-out, zero worker cgroup swap, no OOM or safety violation. The observer saw 136 samples, with a longest gap below 1.002 s. Quarantined diagnostics only: A1 / B1 verdict p95 1.383 / 1.507 s and mean process CPU 7.71 / 7.77 cores. No certified speed or quality comparison. At least 40.61 GiB available RAM and 1,941 MiB free VRAM; peak worker cgroup below 26.20 GiB.

[Measured source](https://github.com/arathi-research/infer-engine/commit/2c1a9b57baecacfa9bf091ce54d6a11dd349c531) · [Reservation](https://github.com/arathi-research/infer-engine/issues/32#issuecomment-8105518922) · [Verified release](https://github.com/arathi-research/infer-engine/issues/32#issuecomment-8105597096). Charged 135.501 s; cumulative 1,299.269 s. Verified the original 256K service and router after ten clean release samples per drain. The post-run diagnostic now distinguishes a truncated stream, an all-hit workload and a split with no GPU reads. It changes no acceptance condition.

- Frozen plan: `fbd6eaf7f58de61a967f4834e29c3b506b7cb5da0f56eddd88612a8932842b42`
- Rejected-window evidence: `532a83ecbea2d9692a3e076e90c57fd3efbca872093456214cfd93fca6c23a16`
- Carry-forward journal: `e26661761df37d6bdac8e39121328fa17c46b4c9dfe73fabbe61fe17f9d57e04`

## Design

Can native CPU/GPU sharing of nonresident experts improve verified coding work? Both recipes use adaptive draft scheduling. The fixed-cost candidate lost reference solves and is excluded. Stock uses on-device hit planning, which sets the decode PCIe fraction to zero. Only B sets `STRATA_VERIFY_DEVICE_HITS=0`, leaving the native link probe, CPU pool and split refinement active. A forced fraction would bypass the probe involved in prefill. This tests the **whole planning and transfer path**, not PCIe in isolation.

Hold the 3090, Qwen4 35B-A3B IQ4_XS, Dec 7 MTP4, minimum p 0.5, suffix lookup, K8V4, one 262,144-token slot, 13 pool workers, automatic cache capacity and prefill limits constant. Start A1 / B1 / B2 / A2 separately. Each gets the same warm-up, 16 original and six transfer jobs, four independent checks and exact tool. Greedy seed 173, 768 tokens per writer, no thinking, retry, trace or prefix reuse. Include failures, grading and the tool in wall time. Compare each B with both controls, reselecting the faster control on every paired whole-task draw (10,000 draws, fixed panel costs charged once).

The native cache percentage divides hits by lookups. Offloaded reads bypass that denominator. Reconcile all 24 native receipts per start and report **writer-only** totals: routes = lookups + offloaded; misses = routes − hits; pool misses = lookups − hits. Require misses on both recipes and actual GPU reads of nonresident experts on both B starts. A configured fraction alone is insufficient.

## Admission and decision

Use `run_deep256_campaign.py` with `--issue 32 --track expert-placement`. Bind the original reviewed ledger digest, remainder digest and [epoch 31 release](https://github.com/arathi-research/infer-engine/issues/31#issuecomment-8105386905) journal digest with `--after-paging`, `--stability-parent` and `--policy-parent` respectively. Freeze before `--execute`. Minimum work allowance 560 s. One window of at most 780 s including at least 180 s for recovery, within the original cumulative 5,400 s budget and expiry.

Require repeatable answers and verdicts within each recipe, no lost solves, six shared originals and at most 3% unchanged-work regression. A speed lead also needs identical outputs, at least 5% more verified work beyond control drift and paired 95% lower bounds above parity. A separate quality lead requires two additional solves over both controls at no less than 85% of the faster rate. No combination or deployment. This short coding workload does not qualify 256K performance.
