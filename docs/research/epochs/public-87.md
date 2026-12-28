# Public 87 · Single-kernel Q8 projections and transfer bandwidth

**Advance the 256-thread kernel to an isolated engine comparison. Keep production unchanged.** It won all 24 direct triplets against stock across the two required shapes. The 128-thread variant saved only 2.40% on the primary shape, short of the [registered 5% threshold](https://github.com/arathi-research/infer-engine/issues/87). Neither candidate ran in the serving model. These results establish projection latency and numerical parity on the fixtures, not a coding or tokens/s improvement.

## What ran

One RTX 3090 (SM86, 82 SMs, 6 MiB L2). The [projection census](public-59.md) counted 100 packed Q8_0 matrices at K2048 → N512 and ten at K2048 → N8192; 818 of 1,091 physical verifier groups had width six. The [probe](../../../research/qwen4/deep256_stream_probe.patch) uses those dimensions and synthetic edge-case inputs from the [independent oracle](../../../research/qwen4/deep256_scale_oracle.hpp), not sampled user activations. It calls the installed stock kernel directly through its packed dispatcher. Each graph contains one kernel. No repacking, global scratch, extra output or split reduction.

The [new kernels](../../../research/qwen4/deep256_q8_stream.cu) move the quant payloads with 4-byte asynchronous copies and expand the scales while the copies are in flight. They use 13,824 dynamic shared bytes per block, just like stock. Four ordered K passes per lane, six signed four-dot chains per pass and the 16/8/4/2/1 XOR tree preserve the arithmetic. At N512, 128 threads spread work across 128 blocks instead of 64, but stage the same activation plane twice as many times. Both launch 492 blocks at N8192. Block size and staging are not independently isolated from specialization.

The initial offline image had a register-offset shuffle fallback and 30 call sites per kernel. The [machine-code check](../../../research/qwen4/deep256_stream_study.py) rejected it before admission. Iterating over complete row groups made the loop exit uniform. The accepted images have zero calls, 30 butterfly shuffles, 24 signed DP4A sites, three async commits and no stack or local traffic. Both use 40 registers per thread versus 45 for stock. These are static counts, not measured occupancy.

## Projection latency

Each row reports median microseconds per whole graph. **N × copies** identifies the addressed working set. Negative time changes are faster; the speed ratio divides the faster control median by the candidate median. A win beats both controls in the same triplet. All calculations use unrounded samples.

| N × copies | Candidate vs control | A first | B | A last | Time change | Speed ratio (paired 95% interval) | Wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 8 | 256 vs stock | 6.463 | 6.087 | 6.460 | -5.77% | 1.0612 (1.0604–1.0638) | 12/12 |
| 512 × 8 | 128 vs stock | 6.467 | 6.312 | 6.468 | -2.40% | 1.0246 (1.0189–1.0266) | 12/12 |
| 512 × 8 | 128 vs 256 | 6.080 | 6.304 | 6.080 | +3.68% | 0.9645 (0.9632–0.9656) | 0/12 |
| 8192 × 1 | 256 vs stock | 30.563 | 26.307 | 30.588 | -13.93% | 1.1618 (1.1593–1.1636) | 12/12 |
| 8192 × 1 | 128 vs stock | 30.612 | 26.264 | 30.608 | -14.19% | 1.1654 (1.1617–1.1666) | 12/12 |
| 8192 × 1 | 128 vs 256 | 26.308 | 26.259 | 26.320 | -0.18% | 1.0019 (0.9995–1.0030) | 7/12 |
| 512 × 1 | 256 vs stock | 4.924 | 4.815 | 4.923 | -2.20% | 1.0225 (0.9820–1.0250) | 11/12 |
| 512 × 1 | 128 vs stock | 4.916 | 5.096 | 4.917 | +3.66% | 0.9647 (0.9632–0.9670) | 0/12 |
| 512 × 1 | 128 vs 256 | 4.812 | 5.107 | 4.808 | +6.21% | 0.9415 (0.9407–0.9439) | 0/12 |

At each condition, 32 warmups per arm preceded 12 rounds rotating three A/B/A contrasts. Each event interval contained 128 graph calls. In all: 108 triplets, 41,472 timed graph calls, 0.544 s of CUDA event time. The [scorer](../../../research/qwen4/deep256_stream_score.py) resamples paired triplets 10,000 times with seed 173. Advancement requires ≥5% less time on rotating N512, a ratio above control drift, a lower bound above one and ≤3% loss at N8192. Only CTA256 passed. The direct large-shape interval between the two candidates includes one. The final single-matrix N512 condition was excluded from selection.

## Memory behavior

The [transfer witness](../../../research/qwen4/deep256_bandwidth.cuh) copied between two disjoint 64 MiB buffers, counting one read and one write per copy. Each side used eight warmups, then 12 samples of eight copies. The source, destination and both guard regions validated byte for byte. Median decimal GB/s was **830.4 before** (range 829.6–831.7) and **831.5 after** (830.2–833.5), a +0.14% change. Timed copies took 31.00 ms total.

[Effective weight rates](../../../research/qwen4/deep256_bandwidth.py) count one logical matrix per graph: N × 64 blocks × 34 bytes divided by latency. Each candidate uses its own faster stock flank. Byte columns are per graph, not multiplied by the number of copies. Inputs and outputs are shown separately, not added to weight rates. These rates are **not** DRAM counters or a percentage of the copy result.

| N × copies | Weight B | Input B | Output B | Stock for 256 GB/s | CTA256 GB/s | Stock for 128 GB/s | CTA128 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 × 8 | 1,114,112 | 13,824 | 12,288 | 172.5 | 183.0 | 172.3 | 176.5 |
| 8192 × 1 | 17,825,792 | 13,824 | 196,608 | 583.2 | 677.6 | 582.4 | 678.7 |
| 512 × 1 | 1,114,112 | 13,824 | 12,288 | 226.3 | 231.4 | 226.6 | 218.6 |

The eight N512 allocations span 8,912,896 weight bytes, larger than L2. Reusing the first allocation lowered stock time by 23.79% and CTA256 time by 20.90% relative to rotation in their direct comparison. The CTA256 advantage narrowed to 2.20%, with an interval crossing one. This is consistent with reuse affecting the benefit; the fixed order and lack of cache counters do not establish residency or a unique bottleneck.

**Next test:** dispatch CTA256 only for these two packed T6/K2048 shapes in a separate research build. Leave all other shapes on stock. Check the actual dispatch, exact verifier outputs and draft acceptance, then compare coding latency and throughput in short and 240K+ contexts between fresh stock controls. Do not select a runtime from the microbenchmark alone.

## Isolation and verification

- [Measured commit](https://github.com/arathi-research/infer-engine/commit/89718c34ba8baf5208ab91a8872c2722076dc6bb) · [checked draft](https://github.com/arathi-research/infer-engine/actions/runs/52392908309). 94 focused portable tests and 66 host/controller tests passed. The [controller](../../../research/qwen4/deep256_campaign_scale.py) replayed [public 84](public-84.md) and verified the same predecessor. The stopped public 80 evidence remained ineligible for timing. No failed or repeated live window.
- Both no-listener processes passed exact stock and host bit parity at both shapes, including both poisons, immutable inputs, guards and graph geometry. The event process repeated parity on every allocation. Each process exited cleanly and passed ten independent release samples. Six probe checkpoints recorded minima of 23,810 MiB free VRAM and 58,943 MiB available RAM, with no worker swap or OOM.
- The exclusive reservation used 60.43 s of 420 s including stock recovery. The public listener closed for the probes. Two polling collectors paused for 62.20 s and returned with new invocations. The separate host observer recorded 61 samples, zero swap in/out, no warning and no violation. Offline replay matched the measured result byte for byte.
- At [release](https://github.com/arathi-research/infer-engine/issues/87#issuecomment-8165498151), the original Qwen4 35B-A3B IQ4_XS solo profile (262,144 tokens, K8V4, MTP depth 4, minimum p 0.5, 13 pool workers) was back on a new verified worker. Both authenticated APIs and all seven services passed. One idle slot, 2,014 MiB free VRAM, 42,627 MiB available RAM, no worker swap or OOM, no trial unit, recovery timer or coordinator claim. No deployment.

| Private evidence | SHA-256 |
| --- | --- |
| Build | `1d156e756cc2d1e0a789a664826e897845fc04241b6097edcca4b168e027e529` |
| SM86 candidate image | `9fc798bbfb07ed96dd74abe0271862d3304361c660638cb8a122f7c7a726126b` |
| Parity and event executable | `c87b2ded10c13fec05ce2f7bf2ab84bea8a82627b3cb24d9f914a8539f86ae09` |
| Frozen plan | `05ce0f14b0168d9861b3437123657961cde534d309b09418c137d2d3ce346d34` |
| Parity frame | `338694a36f7720e6cac48d93bab48bcf4475160472b031c606049757ae121569` |
| Event frame | `41dab393bc2523bea184924e401fc14fe1e2f741c2c8c001c6a2110565ead384` |
| Reservation journal | `e2d1399d1c7fd217bdeefbb63b4123cd175e375e1c56cb976bf1f7c0c2157f9f` |
| Replay evidence | `378971b996dfb72c7b428a76fff589de4210f909224a90b5576ba59fc6ceae36` |
| Decision | `3e4820364c2502a50646c073b7856d79aab2dfe603588f01a9bd981896543905` |
