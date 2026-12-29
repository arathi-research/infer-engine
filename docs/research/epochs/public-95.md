# Public 95 · Qwen4 verifier timing rejected by host paging

[Experiment #95](https://github.com/arathi-research/infer-engine/issues/95) · [PR #96](https://github.com/arathi-research/infer-engine/pull/96) · [measured revision](https://github.com/arathi-research/infer-engine/commit/7f6b78481f29475b1733fe822e57518c9dc2d184) · [draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52420918175) · [replay instructions](../../../research/qwen4/README.md#matched-verifier-timing--public-95)

**Keep stock. No valid timing result.** All six fresh workers matched the reference, including both timestamp probes. The host read 580 pages from swap during the protected window. The [window guard](../../../research/qwen4/deep256_campaign_window.py) rejected the comparison after restoring the service. No speed ranking, confidence interval, coverage estimate or deployment follows from this window. The ticket is spent.

## Where the page-ins occurred

The host reported 2,375,680 bytes (2.27 MiB) swapped in, zero swapped out and no OOM kills. Across 164 samples, 45 intervals raised warnings. The largest interval was 348 KiB and the rolling 60-second peak was 1,588 KiB. No safety limit was exceeded. The [paging monitor](../../../scripts/picker_paging.py) distinguishes warnings from violations: **any** movement invalidates this timing study, even without dangerous or sustained pressure.

| Non-overlapping host counter intervals | Pages in |
| --- | ---: |
| Draining the original worker and the six private workers | 418 |
| Private worker samples ending before readiness | 100 |
| Private worker samples overlapping the writer | 1 |
| Gaps between sampled phases, including handback | 61 |

These are time bounds, not process attribution. For each drain, subtract the first recorded memory counter from the last; for each worker, split consecutive resource sample deltas at the recorded ready and panel-end times. Count the gaps against the full host delta, not as clean intervals. The one observed page-in bin overlapping the stock A1 writer extends past its end. These records do not identify which call or process faulted.

Across 143 sampled worker cgroup records, swap usage, swap-in, swap-out, OOM and OOM-kill counters were zero. During the six arms, minimum available host memory was 42.00 GiB, minimum device free memory was 1,952 MiB, and the largest sampled worker cgroup peak was 15.94 GiB. Free memory does not prevent other processes from reading previously evicted pages.

**Next experiment:** attribute host swap-ins by cgroup and phase around startup and shutdown before another paired GPU run. Separate preflight from measurement, preserve recovery evidence on rejected runs and keep the eligibility rules unchanged. Do not remove individual windows or rerank these clocks.

## What was measured

[Epoch 93](public-93.md) found that identical prompts could take different CPU/GPU paths during prefill. This comparison sets `STRATA_PREFILL_CPU_SHARE=0` throughout while leaving CPU decode misses and on-device expert-hit planning active. Same RTX 3090 and Core i7-14700, Qwen4 35B-A3B IQ4_XS solo, 262,144-token K8V4 slot, MTP loaded, automatic cache, 13 pool workers. One private comparison, no public inference traffic from the study and no change to the deployed model.

Each process ran one cold `utf8-clipping` writer: 193 prompt tokens, then a scripted 63-token reference. All 192 batched prompt residuals must match the prior stock control. The last prompt token is the one-row verifier input. Fourteen six-row windows follow, each with five prescribed proposals. Some proposals are deliberately wrong. The audit checks positions, commit boundaries, 85 original greedy picks and all FP32 logit vectors (248,320 entries each), including 22 discarded rows, against the previous stock result. The imposed continuation is not evidence that the worker solved the task.

The [native timer](../../../research/qwen4/deep256_step_generator.patch) brackets the serial verifier call with a host steady clock. It includes CPU expert work, graph launch accounting, GPU execution and synchronization through the original greedy predictions. It excludes draft construction, commit, prior prompt processing, external logit dumps, logging and streaming. In particular there are no per-layer taps or file writes inside these calls. Exporting logits after each step can still affect the *next* step. The workload is not an uninterrupted conversation, a long-context benchmark or a tokens/s measurement.

In A1/B1/B2/A2, the [graph wrapper](../../../research/qwen4/deep256_step_dispatch.patch) checks the same packed Q8_0 geometry and counts launches in both images. Only B replaces the targeted projections with the [public 87](public-87.md) CTA256 implementation. No timestamp nodes in these four workers. A3/B3 are separate instrumented starts, not additional performance samples.

## What survived the rejection

Every arm reproduced the earlier stock fingerprints for all prompt states, original picks and logit vectors. Each would have accepted 48 of 70 proposals and matched 62 of 63 reference predictions. Each reported 9,398 expert slots, 5,933 resident prompt expert groups, 720 streamed groups, none on the CPU during prefill and 25,960 cache hits in 27,200 decode lookups. The [audit](../../../research/qwen4/deep256_verifier_evidence.py) and an independent read of the private receipts agree. This establishes repeatability for this forced case, not a quality improvement.

All 90 host markers were present. Every six-row step recorded a target graph launch with 100 N512 and ten N8192 projections at K2048. Only A3 and B3 recorded [device timestamps](../../../research/qwen4/deep256_step_stamp.cu): 1,540 start/end pairs each. The intervals include scheduling gaps and graph perturbation; they are not exclusive kernel durations. They must not be added together to infer critical-path savings.

The [registered scorer](../../../research/qwen4/deep256_step_score.py) would have compared the last 13 six-row calls per clean start, holding out the one-row and first six-row calls. Each candidate had to beat the faster stock total by at least 5%, exceed stock drift, clear a paired 95% lower ratio above one, and avoid more than a 3% median or all-14 regression. The eligibility check failed **before** those gates could be used. No decision file was produced. [Replay and ticket reuse](../../../research/qwen4/deep256_engine_ticket.py) both reject this journal.

## Recovery and evidence

The first idle check deferred admission when the host memory pressure average exceeded 1%. It cleared before [reservation](https://github.com/arathi-research/infer-engine/issues/95#issuecomment-8169823217). The sole ticket was charged 163.970 seconds against a 480-second cap. Original stock and router returned under new invocations, with the original 262,144-token profile. The [post-check](https://github.com/arathi-research/infer-engine/issues/95#issuecomment-8169914260) independently verified authenticated model discovery on both ports, idle slot, one GPU worker, seven services including both collectors, and no active trial units. On this exception path the collector cleanup ran, but the normal sealed pause-duration receipt was not written. Do not treat the post-check as proof of the entire pause interval.

Both images reproduced twice against the pinned engine and original CTA256 object. Local checks covered 164 portable and 66 controller cases; prior decisions 89, 91 and 93 replayed byte-for-byte. The raw continuation, hidden states and logits were removed. The following hashes identify private evidence, not a successful decision.

| Binding | SHA-256 |
| --- | --- |
| Public engine | `154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3` |
| Stock timing worker | `2f175bd5097bc1902127af6671938de608b6eca7a5d644beba2190b710b112cf` |
| CTA256 timing worker | `00e4cdd9437355b60fe72842518b21710a15da23535c2ca300e7e3dd4b9b8917` |
| Original CTA256 object | `dce291a59ee5238dcbd376396d3639d1512bb930de401ff35ec5d76b3cfc200d` |
| Build receipt | `724c4fe1d05704bc9caa34db348b9422ef434944bcc60f3f504430249d18f0c2` |
| Frozen plan | `4205da2e401f107cc1ba5559e1a9ee6c524d38ecaaf47acebbf08f508acf9ec2` |
| Reservation journal | `204a8183232b3fe8f383ecce446b82e5d73a01da456bfd50ee8c7a559601d92c` |
| Host paging | `cbe1fe102a436cf71ff65b86d27783e697dd290d2a39d43e31e4b9778e8291de` |
| Verified return | `c57f058cac38b0eacd0fff2ba91c23c534b32b4297fbb3b4afcd3bc9b8185166` |
| Prompt fingerprint list | `e1d88e92407114d89bf7d8876f13100ca12b4b4f72ad559ed64e6a3c98528b52` |
| Original-output receipt | `55ecbadb7ccd9fec92020c57b8de2c9b310ba1cf31899935cb9ca21e18e4d979` |
