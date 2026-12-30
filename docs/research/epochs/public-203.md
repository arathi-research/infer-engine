# Public 203 · Batched prefill changes the final prompt scores

[Issue #203](https://github.com/arathi-research/infer-engine/issues/203) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/85830c19797e5651448132349d07ebeff1006fec) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52665871257) · [Locked contract](https://github.com/arathi-research/infer-engine/issues/203#issuecomment-8207529087) · [Reservation](https://github.com/arathi-research/infer-engine/issues/203#issuecomment-8207848298) · [Handback](https://github.com/arathi-research/infer-engine/issues/203#issuecomment-8207902053)

**Reject batched prefill at the locked score gate; retain the verifier path and stock serving.** The first candidate completed and drained, but all five final-prompt score vectors exceeded the 1% relative L1 limit. The planned A1/B1/B2/A2 bracket stopped before B2 and A2. This is a valid negative, not a repeatability or speed comparison; long-context scaling is gated.

## What ran

The [#201](public-201.md) direct-verifier history was the reference. A1 used native Runtime verifier windows of at most eight tokens; B1 used SDK batched prefill with a 2,048-token cap for the first P−1 tokens, then one verifier token. Both use the same pinned Strata compute libraries, not independent compute implementations. No draft or checkpoint was used. The RTX 3090 run used Q4_LITE IQ4_XS, 40 layers, greedy selection, 13 CPU workers, 4,096 ranked uniform expert slots and 262,144-token capacity; CPU sharing was disabled for batch. All 28 external pins matched.

Each arm processed five requests with input lengths 56, 45, 56, 56 and 1,036, and output lengths 6, 10, 6, 1 and 66. The respective finishes were stop, stop, stop, length and stop. Each final-prompt vector comprised all 248,320 FP32 Q6_K head scores; routes and answer picks were also recorded. No prefix logits were captured.

| Request | Relative L1, verifier vs batch |
|---|---:|
| Arithmetic | 33.33739% |
| Private marker | 55.16310% |
| Arithmetic after reset | 33.33739% |
| One-token cap | 33.33739% |
| Library repair | 30.63230% |

The first failed field was request 0, prompt position 55 (zero-based). Maximum relative RMS was 54.70043%; peak absolute logit difference was 6.3263, with no nonfinite scores. Both arms and #201 produced the same 1,184 output bytes; the marker stayed within its branch. The unforced repair was identical to the one previously graded in #201, not graded again. Matching greedy output does not satisfy the full-score gate.

## Post hoc distribution checks

The verifier control also matched the sealed #201 native arm at all five final-prompt head digests and all 29,760 ordered expert route words from the final prompt token through decode. B1 matched zero of the five head digests and 15,705 of the 29,760 ordered words. This comparison aligns the two trace formats by layer and token; it does not count unobserved prefix routes.

These checks were computed after the decision from sealed arrays; they did not change the locked gate. After subtracting each vector's own mean, L2 error relative to centered A was 36.693%, 53.384%, 36.693%, 36.693% and 29.930%, respectively. Full softmax total variation at temperature 1 was 0.00141655, 0.00059853, 0.00141655, 0.00141655 and 0.00002333. Final-row top expert sets differed in 22, 21, 22, 22 and 20 of 40 layers; the first ordering differences were at layers 6, 0, 6, 6 and 3. The discrepancy persists after removing a common additive shift, while a concentrated distribution can hide it in the chosen output. These observations do not establish a causal mechanism.

## Handback and limits

Minimum free GPU memory was 11,942 MiB in A1 and 10,922 MiB in B1; minimum available host memory was 60,759,121,920 and 60,545,839,104 bytes. Across 76 host intervals, one swap-in page occurred outside the protected coordinator and could not be attributed to a specific task. No swap-out, OOM, scans or worker swap was observed. No timing is claimed.

The rejected ledger closed restored at 78.342 s, and the authenticated original public answer returned at 81.177 s, within the 1,080 s interruption cap including its 180 s reserve. The original worker and 256K preset were restored; the router and both pollers were fresh, and sealed deployment and the idle lane were independently verified. Replay reproduced the decision without another grade. No deployment changed.

**Next diagnostic:** localize the difference with matched final-window width and prefill-state captures, rather than requesting another device grant here. This short, single A1/B1 comparison does not establish long-context behavior, performance or within-arm repeatability.

| Private proof | SHA-256 |
|---|---|
| Reproduced executable | `1f3be8d368ae6949307676fb04df4e0011ffe37676d5391a7305ae8689b88b99` |
| Frozen #203 plan (canonical) | `9d13b7b5ceba4ac530f433ad2c8fb03fe1f057794903a07c3fcd683ff1664d76` |
| Handback proof | `8fd0fbaa280d9f9322151b7ffb6fd12d76d7ccc2be100c609a6ecfb967a3dbcd` |
| Native prefill receipt | `debb6d279568a87df3f54ea3e6a41616adeded37b48e882c8827cb9a0ec2088e` |
| Comparison panel | `3eee874864a99bc9fd90f20f170ee9b2af5d4e6bb0cc3dd47c1693cd27cd2fdb` |
| Comparison paging | `7a8534fb503c86658c76460691c2e1e17d75987881a6cf548f1c60292022e218` |
| Native paging | `6862602cf70ed050c15bbbd3aea72c6b2f12af7a4920033a96518ac1f2f055d5` |
| Verified return | `cab20bfc0b7700a5e003fea901f978e8321d82b96a5c5ed9ecbb3771dd190382` |
| Final host proof | `4df6e220ab86878d05c7ce2392c2d9f6013f81e59bc07b419e09cfc17b02cfab` |
| Diagnostic result | `96eb30e599648fd72a3a4d33fc50ecd04126324854ec1d1d6059a962d612d2eb` |
| Identical output | `394da63051fb7392fbcbd7034f47a357ca0655fcac8d6667cf78a5c0ef6ed3de` |
