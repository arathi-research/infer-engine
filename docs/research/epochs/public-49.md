# Public 49 · Device-planned adaptive placement

**Retain stock.** [Issue #49](https://github.com/arathi-research/infer-engine/issues/49) produced a complete chronology for a separate offline replay. Reading the device table and flushing both streams change the cost of a launch. This was not a speed test or a model qualification.

## What the verifier saw

The installed Qwen4 35B-A3B IQ4_XS solo configuration kept its 262,144-token K8V4 slot, MTP4 (minimum 0.5), 13 CPU workers and automatic expert cache. The private overlay ran with **device-planned hits enabled**, unlike the host-planned shape capture in [public 37](public-37.md). Its 9,400 slots were checked against the actual device table before each verifier launch. No PCIe compute offloads were observed.

| Observation | Count |
|---|---:|
| Startup / short prompt / decode launches | 7 / 3 / 1,095 |
| Adaptive snapshots | 273 |
| Staged / applied replacements | 1,261 / 1,261 |
| Forced drain opportunities, including empty queues | 24 |
| Coding writer physical layer groups / distinct jobs | 43,640 / 1,224,706 |
| Groups with CPU work / CPU jobs | 5,442 / 6,625 |
| Routed writer rows / CPU rows | 1,886,080 / 7,590 |

The 24 uncached request boundaries (warm, 16+6 coding writers, final tool) matched independently observed stream offsets, verifier counts and native cache counters. The normal grader verified 13/22 writers. These were fixed fixtures, not a held-out evaluation. The stricter gain threshold was **not** applied. No claims about counterfactual answers or timings follow from these counts.

## Provenance and recovery

The pinned helpfix object and executable reproduced before instrumenting the generator. The two diagnostic links agreed. [Build and replay procedure](../../../research/qwen4/README.md#adaptive-device-witness--public-49). All raw streams and artifacts remain private.

| SHA-256 | Value |
|---|---|
| Installed control | `154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3` |
| Private diagnostic | `418d79955afd4ff443327089442d977e2f9667745373263b98fb272575357cff` |
| Previous journal | `d0c28bfe7f0efab69f743196fe50d0f97ca3035b4ac988788376a806df1ab827` |
| Plan | `b891c332322c9a9d04a1a8fab81468cbf7b019947ca6cfcd752870317c2fa64e` |
| Journal | `d00eca1dc06d74d34d11a3841708299944797b81adba83cdfb9cee3ff2e62291` |
| Evidence | `35024c8f1944c1d9b1db1765980071c5d58a10f55e9aeb932a2f18a8417d918e` |
| Routes | `4e3a3d23c36d3730da4f9b29a14cec44f1c25bd80ff66682e7768fa13b8ef1c9` |
| Events | `7234e9d9de39a5d3be9d6d57161ea7f278039d54878ecb78570d5d0d63284cad` |

One 88.057 s interruption, 1,784.849 s cumulative out of 5,400. No paging warning, swap-in, swap-out or safety violation. Minimum free device memory was 1,959 MiB. The released worker, fresh original serving generation, idle API, router, picker, monitoring and operator sync were checked. No deployment.
