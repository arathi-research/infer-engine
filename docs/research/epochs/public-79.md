# Public 79 · Paced native pool and worker-local reuse

[Issue #79](https://github.com/arathi-research/infer-engine/issues/79) · **Blocked for timing.** Both CPU alternatives passed the complete untimed comparison. During measurement one sampled connection could not be attributed. Stop, discard the partial series and retain the current Qwen4 35B-A3B IQ4_XS 256K recipe. No CPU policy change or deployment.

## Is the worker remembering previous calls?

The [native pool probe](../../../research/qwen4/deep256_pool.cpp) counts **output rows**, not hardware cache hits. On an eligible singleton, a worker tests the last two expert-blob ranges it processed. The newest matching range may belong to the same call, the immediately preceding call or an earlier call. Width and writer resets are unchanged from [#73](public-73.md). These counts are from the complete untimed pass only; the range partition depends on worker scheduling.

| Slice | Calls | Eligible rows | Recent: same call | Previous call | Older call |
|---|---:|---:|---:|---:|---:|
| Writers 1–16 | 128 | 290,816 | 162,746 | 0 | 0 |
| Writers 17–22 | 128 | 268,288 | 172,698 | 0 | 145 |
| Warm, width one | 32 | 65,536 | 43,712 | 21,142 | 0 |
| Rotating, width one | 32 | 65,536 | 43,712 | 0 | 0 |

Only **145 of 335,589 recent rows (0.043%)** in the two primary slices came from a previous call. The warm control did detect cross-call reuse. The rotating control confirms why a high recent-row count alone does not establish a warm working set. A placement or dispatch decision based on this heuristic needs evidence independent of within-call slicing.

## Workload and interruption

The i7-14700 ran 13 pinned pool workers and one participating host across P and E cores. The [schedule](../../../research/qwen4/deep256_pool_study.py) preserved co-occurring misses in the central 128 calls of each device-planned stratum from [#49](public-49.md), plus 16 warm/rotating controls at T1–8. The 241 selected experts, native IQ4_XS gate/up and Q4_K × Q8_K down, synthetic activations and physical job order matched across arms. Stock (S), K512 AVX-VNNI on singletons (F), and F with generic P-core or stock E-core on recent ranges (R) matched bitwise on **5,380,096 output cells per alternative**. Guards, inactive outputs, dispatch reconciliation and 128 arithmetic/fallback checks passed. Linked stock/generic/K512 word-dot sites: 0/8/16.

The [controller](../../../research/qwen4/deep256_paced_study.py) required ≤60 °C before each grant and woke all participants outside timing. A 100 ms pause followed each complete S/F/R/F/S bracket. The signed-off schedule required 17 brackets per case within 180 seconds. Both primary medians had to save ≥5% versus the faster stock flank, exceed flank drift and clear a paired 95% lower ratio of one (10,000 resamples, seed 173). A >3% secondary loss vetoed a win. R also needed to beat a passing F.

An idle preflight with a connected backend led to a [pre-measurement clarification](https://github.com/arathi-research/infer-engine/issues/79#issuecomment-8161192921). The initial offline package was never measured. The replacement required both ends of each observed monitoring connection and matching service identities. Admission passed. In the **single attempt**, 3,552 parity grants, 570 timed arm grants and 114 of 306 bracket-end markers were observed over 18.85 seconds. Reported package readings ranged from 41 to 53 °C. Socket attribution then failed; the observer cannot establish whether the connection belonged to monitoring or a client. No timing frame or decision was accepted. No latency, confidence interval, speed ranking or token-rate estimate can be reported. No retry.

The shared lease was released; the original service generation remained selected and idle on one 262,144-token K8V4 MTP4 slot. Worker swap and OOM kills were zero, throttle counters read zero, and the router and monitoring were active. The post-check showed 1,906 MiB free VRAM and 37,433 MiB available RAM; these are not continuous minima. Thirty-five focused checks and [draft CI](https://github.com/arathi-research/infer-engine/actions/runs/52365162444) passed.

| Private evidence | SHA-256 |
|---|---|
| Selected native ranges | `f665ab15b06286cfeac01e471fce88fc4da94560596a3732d8af923c7b5d868b` |
| Call plan | `2777c32e35eb0a2528bffa10994f8fea97dc2f2e1d9f55677a178d7a0bc780f8` |
| Probe | `d3b7cac3143746647de25e246b4a75366daf45e21507c833d34cb9a68039d9f1` |
| Measured build | `47c43d04ec4614f03db20f41e08694c3d3e4ec88d435932d125c38da220a67ba` |
| Untimed frame only | `d57742e006537bcd18335cfbb9b0eb913c6eaaf0e41727f6c7972dff8a95074e` |
| Interrupted thermal journal | `f6a15b703f21882971c71ffd1f04e31ff3a594ea3f822113106b46388fd66d1f` |
