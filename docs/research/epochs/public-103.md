# Public 103 · RAM backing for evicted GPU experts

[Issue #103](https://github.com/arathi-research/infer-engine/issues/103) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/577b624450cd2cb6b0603cf99fd9121fe9e91bb9) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52430927350)

**Retain.** Keeping 2 GiB of newly uploaded experts avoided just 8 of 968 return copies. Preloading the initially unbacked weights could instead remove 44.7% and 24.1% of writer transfer bytes, at a 6.10 GiB startup fill. Test that separately; do not enable it.

## Why retention misses the traffic

Reconstruct the initial 9,400 GPU slots, host presence and pin maps of [public 49](public-49.md). Keep all 1,105 observed launches, 273 selection points and 1,261 applied swaps. Match prelaunch residency, exchange kinds, publication lag, forced drains, terminal state and [public 50](public-50.md) stock counts. Do not invent a final drain. The two tables cover writers only; startup, warm-up and the terminal tool still advance the replay.

| Writers | Skipped | One-way | Exchange | Publications | Forced | Cold victims MiB |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | 0 | 224 | 941 | 157 | 7 | 1521.00 |
| 6 | 0 | 58 | 27 | 55 | 3 | 39.00 |

A one-way upload has no return transfer to save. On an exchange, the stock backing passes to the victim. The proposed FIFO keeps redundant backing for the entrant after publication. Only an **already backed** victim can skip the next return. For 960 of the 968 writer exchanges the victim had never acquired backing in this run. More room for previously uploaded entries does not address these cold victims.

| Writers | Backing | Upload MiB | Return MiB | Peak supplement MiB | Avoided MiB | Traffic saved |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | stock | 1893.12 | 1529.12 | 0.00 | 0.00 | 0.0% |
| 16 | fifo_512_mib | 1893.12 | 1524.25 | 511.88 | 4.88 | 0.1% |
| 16 | fifo_2_gib | 1893.12 | 1521.00 | 1521.00 | 8.12 | 0.2% |
| 16 | full_table | 1893.12 | 1521.00 | 1521.00 | 8.12 | 0.2% |
| 16 | initial_immutable_backing | 1893.12 | 0.00 | 7294.62 | 1529.12 | 44.7% |
| 6 | stock | 138.12 | 43.88 | 0.00 | 0.00 | 0.0% |
| 6 | fifo_512_mib | 138.12 | 42.25 | 511.88 | 1.62 | 0.9% |
| 6 | fifo_2_gib | 138.12 | 39.00 | 1560.00 | 4.88 | 2.7% |
| 6 | full_table | 138.12 | 39.00 | 1560.00 | 4.88 | 2.7% |
| 6 | initial_immutable_backing | 138.12 | 0.00 | 7314.12 | 43.88 | 24.1% |

Full retention and 2 GiB have identical savings. The 2 GiB primary saves five and three 1.625 MiB copies respectively, below 10% of total traffic in both groups. Host-to-device work does not change. `Peak supplement` is payload, not a memory allocation or process RSS.

## A different RAM hypothesis

`initial_immutable_backing` is a separate upper bound, **not** the registered winner. Fill all 3,842 initially unbacked GPU residents from immutable weights before serving, then allow full retention. The model charges 6,546,522,112 additional host bytes upfront, with peak supplemental backing of 7.14 GiB. It removes 1573.00 MiB in writer return transfers. The initial fill is 3.97 times that saving in bytes; it is not the same link, and repeated traffic need not resemble a fresh start.

For a follow-up, compare the cost of retaining the original host allocation during loader upload against refilling from storage. Verify immutable contents and asynchronous buffer lifetime, identical placement and outputs, peak cgroup memory, startup cost, and end-to-end cold and warm times before considering release. This replay neither allocates the supplement nor measures bandwidth or speed.

## Reproduction

Run [`deep256_host_mirror.study(source)`](../../../research/qwen4/deep256_host_mirror.py) on the pinned public-49 private capture. Serialize sorted two-space JSON with a final newline. The focused local checks passed (10 tests); portable CI also passed on the measured revision.

- Exchange events: `7234e9d9de39a5d3be9d6d57161ea7f278039d54878ecb78570d5d0d63284cad`
- Aggregate SHA-256: `1b35484325647369041750e3e2fe77f6ec584954c0ce3550fc03e9ae645eb913`
