# Public epoch 32 · CPU and PCIe placement of decode misses

[Registered protocol](https://github.com/arathi-research/infer-engine/issues/32) · [Scheduling screen](public-31.md) · [Harness](../../../research/qwen4/deep256_campaign_policy.py)

## Design

Can native CPU/GPU sharing of nonresident experts improve verified coding work? Both recipes use adaptive draft scheduling. The fixed-cost candidate lost reference solves and is excluded. Stock uses on-device hit planning, which sets the decode PCIe fraction to zero. Only B sets `STRATA_VERIFY_DEVICE_HITS=0`, leaving the native link probe, CPU pool and split refinement active. A forced fraction would bypass the probe involved in prefill. This tests the **whole planning and transfer path**, not PCIe in isolation.

Hold the 3090, Qwen4 35B-A3B IQ4_XS, Dec 7 MTP4, minimum p 0.5, suffix lookup, K8V4, one 262,144-token slot, 13 pool workers, automatic cache capacity and prefill limits constant. Start A1 / B1 / B2 / A2 separately. Each gets the same warm-up, 16 original and six transfer jobs, four independent checks and exact tool. Greedy seed 173, 768 tokens per writer, no thinking, retry, trace or prefix reuse. Include failures, grading and the tool in wall time. Compare each B with both controls, reselecting the faster control on every paired whole-task draw (10,000 draws, fixed panel costs charged once).

The native cache percentage divides hits by lookups. Offloaded reads bypass that denominator. Reconcile all 24 native receipts per start and report **writer-only** totals: routes = lookups + offloaded; misses = routes − hits; pool misses = lookups − hits. Require misses on both recipes and actual GPU reads of nonresident experts on both B starts. A configured fraction alone is insufficient.

## Admission and decision

Use `run_deep256_campaign.py` with `--issue 32 --track expert-placement`. Bind the original reviewed ledger digest, remainder digest and [epoch 31 release](https://github.com/arathi-research/infer-engine/issues/31#issuecomment-8105386905) journal digest with `--after-paging`, `--stability-parent` and `--policy-parent` respectively. Freeze before `--execute`. Minimum work allowance 560 s. One window of at most 780 s including at least 180 s for recovery, within the original cumulative 5,400 s budget and expiry.

Require repeatable answers and verdicts within each recipe, no lost solves, six shared originals and at most 3% unchanged-work regression. A speed lead also needs identical outputs, at least 5% more verified work beyond control drift and paired 95% lower bounds above parity. A separate quality lead requires two additional solves over both controls at no less than 85% of the faster rate. No combination or deployment. This short coding workload does not qualify 256K performance.
