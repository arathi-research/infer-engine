# Public 111 · How much reuse fits in a CPU expert cache?

[Issue #111](https://github.com/arathi-research/infer-engine/issues/111) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/5647224651884d29f284103a9e22a350042408a9) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52434591335)

**Retain.** At 256 MiB only 24.4% and 32.0% of CPU rows hit; avoided expansion covered less than half the fill bytes in both groups. The 1 GiB sensitivity case crosses both byte thresholds, but it does not establish a faster or equivalent compute path.

## Workload and accounting

The [public 49](public-49.md) tap recorded 43,640 physical writer dispatches. Width-12 requests are split, not collapsed. The [public 50](public-50.md) CPU reference has 5,847 jobs / 6,775 rows in the first 16 writers and 778 jobs / 815 rows in the six transfer writers. These are fixed diagnostic routes, not evidence that the tapped binary qualifies or that the stock model runs faster.

For each CPU miss use the ordered (layer, expert) identity. A grouped job is one potential expansion even if it serves several rows. Eliminate GPU hits from this cache: they neither fill nor refresh it. Start empty on the first original writer and keep state into the transfer panel. A first touch on transfer therefore means absent from all earlier CPU work, not just this repository.

A Fenwick tree marks each distinct key at its latest job; the number of newer marks is its stack distance. Count a hit below the number of whole triples that fit in a least-recently-used cache. A gate, up and down triple in FP16 costs `3 × 2,048 × 512 × 2 = 6,291,456` bytes before metadata. Percentiles use nearest ranks on repeats only. The unlimited column still pays for every first touch.

| Writers | CPU jobs | CPU rows | Cold jobs | Cold rows | Reuse p50 | Reuse p95 | No-cache expansion MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 5847 | 6775 | 1494 | 1698 | 91 | 536 | 35,082 |
| 6 | 778 | 815 | 90 | 96 | 83 | 518 | 4,668 |

## Hypothetical expansion traffic

| Writers | MiB | Triples | Hits | Same-writer rows | Cross-writer rows | Rows hit | Fill MiB | Avoided MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | 64 | 10 | 344 | 451 | 0 | 6.7% | 33,018 | 2,064 |
| 16 | 256 | 42 | 1342 | 1628 | 26 | 24.4% | 27,030 | 8,052 |
| 16 | 1024 | 170 | 2977 | 3155 | 429 | 52.9% | 17,220 | 17,862 |
| 16 | unbounded | ∞ | 4353 | 3329 | 1748 | 74.9% | 8,964 | 26,118 |
| 6 | 64 | 10 | 113 | 125 | 0 | 15.3% | 3,990 | 678 |
| 6 | 256 | 42 | 243 | 248 | 13 | 32.0% | 3,210 | 1,458 |
| 6 | 1024 | 170 | 487 | 294 | 216 | 62.6% | 1,746 | 2,922 |
| 6 | unbounded | ∞ | 688 | 294 | 425 | 88.2% | 540 | 4,128 |

`Hits` counts jobs; the two locality columns count rows and classify the most recent preceding use. Fill and avoided bytes add to the no-cache expansion for every budget. They do not measure bus traffic, actual allocated RAM, or work the current quantized CPU kernels necessarily perform.

## Decision

The primary budget fits 42 triples, well below the median reuse distances of 91 and 83 other keys. It fails the 25% row threshold on the original repairs. Avoided bytes cover only 29.8% and 45.4% of fills respectively. Only 26 and 13 rows hit across writers at that size.

One GiB fits 170 triples. As a secondary observation, avoided bytes exceed fills by 642 MiB on the original jobs and 1,176 MiB on transfer. This does **not** make it the winner of the registered 256 MiB comparison. An implementation would also pay lookup, conversion, additional memory reads and synchronization. It must compare against native quantized arithmetic, not an imaginary system expanding every miss. The [signed product probe](public-110.md) illustrates why exactness needs its own gate. Prefer testing the [immutable backing option](public-103.md) first: it leaves the weight representation unchanged.

## Reproduction

From `research/qwen4`, call [`deep256_reuse_distance.study(source)`](../../../research/qwen4/deep256_reuse_distance.py) with the private issue-49 capture directory. Exhaust the stream: final counters and boundary validation are part of the evidence. Serialize the returned object as sorted two-space JSON with a final newline. The focused local checks passed (9 tests); portable CI also passed on the measured revision.

- route stream: `4e3a3d23c36d3730da4f9b29a14cec44f1c25bd80ff66682e7768fa13b8ef1c9`
- exchange log: `7234e9d9de39a5d3be9d6d57161ea7f278039d54878ecb78570d5d0d63284cad`
- Aggregate SHA-256: `05f113b6af460009eb21ef98889c2033d50243d6587b1614d519a64492b8ddcc`
