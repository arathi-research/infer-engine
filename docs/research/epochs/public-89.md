# Public 89 · CTA256 in the Qwen4 verifier

**Retain stock.** The faster [public 87 projection](public-87.md) ran in the actual verifier at both widths. Neither of the two private workers qualified. Even the stock controls returned different answers and solved different tasks. These measurements do not establish that the kernel caused a gain, a slowdown or the answer changes. No deployment.

[Registered experiment](https://github.com/arathi-research/infer-engine/issues/89) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/7586dc08c9eaba7a8e27488a869d9d6f8c0bd149) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52401671748) · [Reservation](https://github.com/arathi-research/infer-engine/issues/89#issuecomment-8166762200) · [Return](https://github.com/arathi-research/infer-engine/issues/89#issuecomment-8167004788)

## What ran

One RTX 3090, Core i7-14700, 64 GiB host RAM. Qwen4 35B-A3B IQ4_XS, one 262,144-token slot, K8V4, MTP depth 4 with minimum p 0.5, suffix lookup, 13 pool workers and automatic expert placement. All four fresh workers had 9,398 expert slots. Same arguments and environment, greedy, reasoning off, seed 173. No parallel traffic or retries.

- **A1 and A2:** the installed engine in an isolated worker. The [builder](../../../research/qwen4/deep256_cta_build.py) first reproduced the installed link byte for byte.
- **B1 and B2:** independent workers using the same private executable. Two compilations of the [graph wrapper](../../../research/qwen4/deep256_cta_dispatch.cpp) and relinks gave identical bytes. It clones matching graphs at instantiation and changes only the measured packed Q8_0 T6, K2048, N512 or N8192 nodes. It checks the symbol, arguments, alignment, grid, 256 threads and 13,824 shared bytes, and reads back the replacement. The device object is the exact public 87 object; no CTA128 dispatch, split-K or changes to eager kernels. All wrapper and observation overhead belongs to B.
- **Per worker:** one warm-up, 16 original and six transfer coding tasks with the existing isolated graders (four additional holdout checks), one tool call, a cold three-key retrieval and six independent transfer repairs over its checkpoint. The [panel](../../../research/qwen4/deep256_cta_panel.py) bound all 31 requests to the rendered manifests. Across the four workers: 124 requests, 88 short writers and 24 long writers. The short clock includes the graders and tool, not warm-up. Long replies below exclude cold retrieval. Native decode is total output tokens divided by aggregate native decode seconds, not end-to-end throughput.

## Verified work and latency

All rates are **descriptive**. Order is execution order. Each timing column marked median is over that worker's writers, not over repeated workers.

| Worker | Short solves (original + transfer) | Wall s | Verified/h | Median first token ms | Median reply ms | Native tok/s | Drafts accepted / offered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 stock | 12 + 3 | 21.254 | 2,541 | 203.9 | 799.9 | 413.1 | 4,584 / 4,833 |
| B1 CTA256 | 11 + 3 | 21.718 | 2,321 | 205.5 | 822.3 | 404.5 | 4,546 / 4,800 |
| B2 CTA256 | 11 + 3 | 21.816 | 2,310 | 207.3 | 818.0 | 402.5 | 4,557 / 4,755 |
| A2 stock | 9 + 3 | 22.019 | 1,962 | 208.0 | 812.1 | 400.6 | 4,615 / 4,884 |

All four cold requests found the three keys at 240,392 prompt tokens with no reuse. The six warm prompts were 240,908–240,979 tokens and each reused 240,387–240,427 tokens.

| Worker | Cold first token s | Long solves / 6 | Median warm first token ms | Median warm reply ms | Native tok/s | Drafts accepted / offered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 stock | 71.803 | 4 | 347.9 | 1,194.7 | 331.4 | 1,535 / 1,620 |
| B1 CTA256 | 73.135 | 3 | 349.2 | 1,246.9 | 326.4 | 1,564 / 1,652 |
| B2 CTA256 | 73.268 | 4 | 350.4 | 1,214.3 | 325.0 | 1,512 / 1,610 |
| A2 stock | 73.344 | 4 | 348.5 | 1,247.2 | 322.5 | 1,550 / 1,657 |

The [paired comparison](../../../research/qwen4/deep256_campaign.py) resampled 22 matched tasks 10,000 times with seed 173, keeping unassigned costs fixed and choosing the higher-rate stock control in each draw. These intervals describe variation across tasks, not across machines or independent repetitions of the experiment.

| Contrast vs stronger stock | Short rate ratio | Paired 95% interval | Shared original solves | Short solves lost vs either control | Long solves lost vs either control |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 | 0.913 | 0.770–0.983 | 9 | 1 | 1 |
| B2 | 0.909 | 0.641–1.241 | 9 | 3 | 0 |

The stock rate ratio itself was 1.295. Neither candidate gained 5%, beat control drift or had a lower bound above one. B1's warm median reply also regressed 4.36% versus the faster control, beyond the 3% limit. Equal solve totals can conceal different failures: B2 lost three stock solves and gained two. No smaller subset was substituted for the registered panel.

## Did the same work run?

The [native audit](../../../research/qwen4/deep256_cta_evidence.py) matched all prompt, cache, output and draft counts to the streamed requests. The wrapper logged the first successful changed graph launch and then every 32nd. The table counts **observed samples and nodes in those samples**, not total launches. Warm-up, tool and retrieval samples do not count as writer evidence. Neither control had a CTA256 marker.

| Candidate | Short launch samples | Short N512 / N8192 nodes | Long launch samples | Long N512 / N8192 nodes |
| --- | ---: | ---: | ---: | ---: |
| B1 | 24 | 2,400 / 240 | 5 | 900 / 90 |
| B2 | 22 | 2,200 / 220 | 5 | 900 / 90 |

**Dispatch matched the intended shapes, but generated work did not match.** The two stock workers disagreed on five short answers and one long answer. Across all four workers, 14 of 22 short answers and three of six long answers were identical. None of those 17 tasks also had identical token, draft-offer and acceptance counts across all four starts. On the first short writer alone all workers produced the same 76-token answer and accepted 57 drafts, but offered 75, 72, 72 and 65 respectively. Aggregate acceptance percentages hide that difference. These are response and counter comparisons, not proof of bitwise identity for intermediate verifier tensors.

For scale only, applying public 87's isolated median differences to one sampled group of 100 small and ten large nodes gives about **80 µs** (100 × 0.373 µs + 10 × 4.256 µs). That is not measured engine time: the microbenchmark's reuse, overlap and launch conditions differ. At A1's solve count a 5% rate gain would require saving about **1.01 s** on the short panel. Improving an individual projection does not guarantee that much end-to-end savings.

**Next test:** replay one fixed verifier input and the same draft sequence on both images. Record the first differing proposal, accepted position and verifier output, beginning with two stock replays. Only time identical work, and measure how much of the complete verifier step these projections actually occupy before tuning another kernel. Keep the adaptive serving recipe unchanged.

## Recovery and evidence

129 focused portable checks and 66 controller checks passed. The previous projection decision replayed byte for byte before admission. The [controller](../../../research/qwen4/deep256_campaign_engine.py) used one 532.21 s reservation out of 780 s including recovery. No interrupted attempt. The public router closed for measurement. Two collectors paused for 533.90 s and returned on new invocations. Each private worker drained with ten clean samples. Across 901 resource samples the minima were 1,892 MiB free VRAM and 42,255 MiB available RAM; peak measured worker cgroup usage was 16,532 MiB. No worker swap or OOM. The independent host observer recorded 532 samples, zero swap in or out, no warning and no violation.

Both authenticated model APIs and all seven service checks passed after the original stock profile returned on a new generation. One idle 262,144-token slot, 2,014 MiB free VRAM, 42,777 MiB available RAM, no trial unit, recovery timer or coordinator claim. Offline replay reproduced the decision byte for byte. The ticket is spent.

| Private evidence | SHA-256 |
| --- | --- |
| Stock executable | `154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3` |
| Public 87 device object | `dce291a59ee5238dcbd376396d3639d1512bb930de401ff35ec5d76b3cfc200d` |
| Engine build manifest | `a6f9a749e1de9015404114e0a1c140b1393076524a92f0b99656032f6ca02dfe` |
| CTA256 executable | `e167cfca52ecdf413d94a82b517385545cf26637574510ad56eff1389e14172b` |
| Frozen plan | `2e229e1ee6dda989ef56be7be79b0c5f9a075e4821cf1bea6c059346d5db0acf` |
| Reservation journal | `eb621aabbf1dda352f09a5943aa5bf17be13a3f1ffc711288750e606350fffaa` |
| Replay evidence | `f805a99ccc2f6a4f29b5203fd7d67a59eff08cb3afee12e0dd102c610be11060` |
| Decision | `551b74bc65333128ad8ba9f66e51025fc27677caecce0a69b4c680eb4682cb8e` |
