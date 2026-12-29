# Public 93 · Prompt sharing and Qwen4 verifier repeatability

**Retain stock.** The two default starts assigned 547 vs 60 prompt expert groups to the CPU. All 192 final prompt states and 85 logit vectors differed; only two discarded predictions changed. With CPU work disabled **only for prefill**, all three stock and both CTA256 starts matched bit-for-bit on this tape. Both widths ran in each of 28 measured candidate windows. No committed prediction changed. That gives us a control for timing, not a speed or quality win.

## What was held constant

[Public 91](public-91.md) first saw two stock workers disagree at layer 9 of the last prompt row. The captures there began at position 192. This trial also records the 192 earlier prompt positions at the existing, synchronized handoff to the draft head. Each fingerprint covers the complete final FP32 residual (four streams of width 2,048), not the KV cache or each intermediate prompt layer. Differences identify a boundary, not the responsible instruction or an error magnitude.

One RTX 3090, i7-14700, Qwen4 35B-A3B IQ4_XS, one 262,144-token K8V4 slot, MTP loaded, automatic cache sizing and 13 pool workers. The engine still planned decode hits on the GPU and sent decode misses to CPU workers. No prefix reuse. The two stock settings used the **same executable**. Only the disabled setting used `STRATA_PREFILL_CPU_SHARE=0`; neither used the combined deterministic mode. Native counter deltas measure how many expert-layer groups finished on the CPU, not the number of prompt tokens.

- D1/D2: two fresh default starts. A1/A2: two fresh disabled-share starts. Measure both within-policy contrasts; D1 versus A1 describes a policy change, not repeat drift.
- Conditional B1/B2 then closing A3: keep sharing disabled. Require CPU work in both defaults, no prompt CPU work in disabled starts, equal cache capacity and bitwise-equal A controls. Compare each next start to A1 and stop at the first discrepancy. B replaces only the two packed Q8 projection widths; require the graph witness inside every measured six-row window.
- Same cold `utf8-clipping` writer and tokenizer as #91: 193 prompt tokens, then a scripted 63-token reference including end of turn. The first verifier row takes the last prompt token. Fourteen six-row windows follow. Each start compares all 85 inputs, 39 layer outputs per row, full 248,320-entry FP32 logit vectors and original greedy choices **before** substitution. There are 63 committed positions and 22 rejected positions. Draft counts refer to the 70 proposals on this tape, not a free-running answer.

| Fresh workers | CPU groups | GPU resident | GPU streamed | Balancer readings | Decode cache hits / 27,200 |
| --- | ---: | ---: | ---: | ---: | ---: |
| D1 | 547 | 5,985 | 166 | 35 | 25,967 |
| D2 | 60 | 5,963 | 664 | 5 | 25,975 |
| A1, A2, B1, B2, A3 (each) | 0 | 5,933 | 720 | 0 | 25,960 |

All seven workers had 9,398 expert slots. The disabled-share workers still served 1,240 decode misses apiece. All seven matched 62 of 63 reference tokens on the committed rows and would have accepted 48 of the 70 scripted draft proposals. Comparing predictions between workers is different from comparing them with the imposed reference.

## Repeatability

| Same-input comparison | Prompt rows changed / 192 | Layer vectors changed / 3,315 | Logit vectors changed / 85 | Committed picks changed / 63 | Rejected picks changed / 22 |
| --- | ---: | ---: | ---: | ---: | ---: |
| D1 vs D2 | 192 | 2,975 | 85 | 0 | 2 |
| D1 vs A1 | 192 | 3,145 | 85 | 0 | 0 |
| A1 vs A2 | 0 | 0 | 0 | 0 | 0 |
| A1 vs B1 | 0 | 0 | 0 | 0 | 0 |
| A1 vs B2 | 0 | 0 | 0 | 0 | 0 |
| A1 vs A3 | 0 | 0 | 0 | 0 | 0 |

The native balancer measures work per nonresident expert and uses recent timing ratios to decide whether to share a layer. Identical startup limits therefore did not imply identical placement.

The first different final prompt residual was already at position 0. The first different verifier tap was at position 192, layer 4, not layer 9 as in [public 91](public-91.md). The two different picks were both on rejected rows (positions 211 and 229). In contrast, the two disabled-share controls agreed at every captured position. This isolates a useful repeatability control on this writer, not a faulty layer or a general guarantee of deterministic decoding. Coordinates are zero-based.

D1 versus A1 also differed from prompt position 0. Its first different verifier tap was at position 192, layer 2. That comparison changes policy. It does not measure instability within one setting. All six contrasts used identical input rows and commit boundaries.

## What this establishes

The disabled-share baseline was repeatable across three fresh stock starts and both CTA256 starts on this one writer. Each candidate dispatched 14 measured T6 graphs. Each graph included 100 replacement nodes at N512 and ten at N8192. Across both candidates that is 28 measured launches, 2,800 small and 280 large projection nodes. No startup or prefill launches contribute to those counts.

This is not a quality pass. The continuation was imposed after reading predictions; no natural continuation or repair was graded. The same 14 windows were repeated, not 28 independent prompts. Capturing and copying the full FP32 outputs changes timing. This small, instrumented comparison cannot estimate a throughput gain, first-token latency penalty or confidence interval for production traffic. The 256K slot was configured, not filled.

**Next test:** Time complete six-row verifier steps with prompt CPU sharing disabled in both arms. Use paired stock and CTA256 starts on the same validated tape, move tensor copies and disk I/O outside the timed interval, check outputs on both sides, and measure how much of each step is actually spent on the two projections. Do not change the serving default on a microbenchmark.

## Return and replay

[Public service restored](https://github.com/arathi-research/infer-engine/issues/93#issuecomment-8168901059). One reservation, no retry. The controller charged 185.02 s of 480 s including recovery. The two collectors paused for 186.84 s. Across 140 worker samples, minimum free VRAM was 1,962 MiB, minimum available RAM was 41.46 GiB and peak worker cgroup usage was 15.88 GiB. No worker swap or OOM. The separate host observer saw zero pages swapped in or out, no warning and no violation in 185 samples. Both APIs and seven service checks passed on a new stock generation with one idle 262,144-token slot. No trial unit or recovery claim remained.

Offline replay reproduced the decision byte for byte. An independent comparison of all six pairs reproduced the change counts, first differences and committed versus rejected positions. No raw capture files remained. `status=matched` records equality under the controlled policy; `passed=false` and `deployment=false` keep that distinct from qualification.

## Reproduction

[Issue #93](https://github.com/arathi-research/infer-engine/issues/93) · [PR #94](https://github.com/arathi-research/infer-engine/pull/94) · [reservation](https://github.com/arathi-research/infer-engine/issues/93#issuecomment-8168807170) · [measured revision](https://github.com/arathi-research/infer-engine/commit/7aa0daaa612b02c0b5efb446f497b795c5117058) · [draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52414724039) · [instructions](../../../research/qwen4/README.md#prompt-cpu-sharing--public-93)

149 portable checks and 66 controller checks passed. Both #89 and #91 reproduced byte-for-byte from the new checkout. The build reproduced the installed engine first, then both diagnostic links twice with devices hidden. The 1,422 frozen inputs bind the same #91 verifier schedule and the previous stock return. The evidence below uses canonical plan and evidence digests; individual position labels stay private.

| Binding | SHA-256 |
| --- | --- |
| Public engine | `154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3` |
| Private stock projections | `c98db3cff203800207664544525cc7642c515723fe74f9e06cdd4f433213aefe` |
| Private CTA256 projections | `b169de22cee3256ee0ebd59b980913f6d4ada4cce461791ed9f6037f9747ddbf` |
| CTA256 object | `dce291a59ee5238dcbd376396d3639d1512bb930de401ff35ec5d76b3cfc200d` |
| Build receipt | `60f8b5d9a99c519caf4a9806fd9dfdc5dc0c1917128942df6da3c70de00f9779` |
| Plan | `d2cfe68177a622ab20527ceae1ddf6a3b31f6da7ec0af4dce8787fecd8ae7413` |
| Journal | `2380ccfe64c34e157f74654c96e39313b033239826a4df0ecbe235b14db4f60a` |
| Replay evidence | `789069974662bd94285aa776f5d9516c8c721b1a1a83675a7417d1230bf0e23c` |
| Decision | `da04cdfdc224dd0e712482b95e843e362b5cd8a6a500bace20a23a774c098727` |
