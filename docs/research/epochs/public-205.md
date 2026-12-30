# Public 205 · Scoped native checkpoints and continuation

[Issue #205](https://github.com/arathi-research/infer-engine/issues/205) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/f433f96ff66fcc908befa03db1c7415fc2b5919d) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52669667968) · [Locked panel](https://github.com/arathi-research/infer-engine/issues/205#issuecomment-8207902424) · [Reservation](https://github.com/arathi-research/infer-engine/issues/205#issuecomment-8208449153) · [Handback](https://github.com/arathi-research/infer-engine/issues/205#issuecomment-8208518485)

**Retain the opt-in native session path, not a serving change.** On one repeated library repair, restoring a 960-token cut reduced median time to the first prediction from 5.778 s to 0.462 s. Saving the cut added 72 ms to the first reply. Counting both requests, the median fell from 13.116 s to 7.872 s (40.0%). This is a short, exact-prefix result, not a general coding-rate or 256K quality estimate.

## Experiment

This builds on [#204](public-204.md) but keeps its fixed-placement control. One RTX 3090, Q4_LITE IQ4_XS, 40 layers, 262,144-token capacity, 13 CPU workers, 4,096 fixed expert slots, greedy full Q6_K head, K8V4, 512 MiB cache cap. The native executable owns the conversation and restore logic; it still uses pinned Strata compute libraries. No draft, concurrent requests, auto placement or batched prefill. The controller authenticated [#203](public-203.md)'s negative result and return, not its candidate. All 28 external pins matched. This was one new window, not a retry of the failed prefill test.

Four fresh workers ran serially: A1/B1/B2/A2, 13 requests each. A rebuilt the exact prefix and suffix with the same verifier segmentation as B and replayed prior committed inputs before each continuation. B used RAM capture, restore and live append. Time runs from entry to the native session driver to the first prediction or to final commit wait and cursor publication. It includes reset, required capture, restore and readback, not model loading, tokenization, HTTP or queueing.

## Correctness

- All 13 visible token sequences, decoded answers, terminal states, committed positions and pending tokens agreed across all four workers. All five inherited controls also matched the authenticated [#201](public-201.md) reference output. This comparison did not collect every intermediate logit or prove arbitrary state equivalence.
- Both B workers hit only rows 0, 1, 3 and 11 (zero-based): immediate eight-token round trip, private A, A after private B, and the repeated repair. The private marker, changed revision and post-reset lookup missed. No marker appeared outside its control. The two workers reused 1,968 tokens in total. A had no hits or transfers.
- After a stop, the two-token raw continuation advanced the committed cursor from 62 to 70 with six visible tokens. After a one-token length cap, position 56 had one pending token. Consuming it once, then one raw token and four output tokens, ended at 62. Neither stop token was fed back.
- Eight repair replies (first and repeat in each worker) were identical, 66 visible tokens, stop at committed position 1,102. The one distinct unforced submission passed primary and holdout after clean handback. No regrading during replay.

## Measured repair time

The 1,036-token repair leaves 76 prompt tokens after the cut. Each cell below is the median of two workers. The combined row uses the sum of the two actual request durations within each worker; it is a descriptive cost check, not another trial.

| In-engine metric | A: segmented replay | B: save then restore |
|---|---:|---:|
| First request, first prediction | 5.782 s | 5.848 s |
| First request, reply | 6.557 s | 6.628 s |
| Repeat, first prediction | 5.778 s | 0.462 s |
| Repeat, reply | 6.559 s | 1.243 s |
| First + repeat, replies | 13.116 s | 7.872 s |
| First, illustrative verified repairs/h | 531.0 | 524.9 |
| Repeat, illustrative verified repairs/h | 530.3 | 2,444.0 |

Repeat reply times were 6.542 and 6.576 s for A, 1.242 and 1.244 s for B. Each illustrative rate charges the same measured 0.229948 s primary-plus-holdout cost to that reply, then takes the median of the two rates. Only one solution was checked; no hour-long throughput trial or independent task sample is implied. The warm gain comes from skipped prompt work, not a demonstrated improvement in decode speed.

## Memory, evidence and recovery

The image contains the committed K8V4 cells, indexer state, recurrent state and PLE history. Capture followed a fence; every restored device byte was read back and checked before reuse. A failed transfer invalidates the session. A safe miss runs cold. The eight-token and 960-token images transferred 66,244,392 and 75,231,272 device bytes respectively on capture. Across B1 and B2, capture moved 282,951,328 bytes and restore plus readback moved 1,095,857,792 bytes. Peak retained charge including metadata was 75,252,358 bytes (71.77 MiB). The fixed state cost argues against assuming that tiny cuts pay off.

The 105 worker observations saw at least 11,922 MiB free VRAM and 56.455 GiB available host RAM. The 144-sample host observer reported no warning. Across the complete window, swap reads, writes, direct and background reclaim, and OOM kills all had zero delta. Four workers drained. The journal charged 146.113 s; the original 256K worker, public answer, router, both collectors and idle lane were verified by 148.956 s, within the 1,320 s cap. No second admission or deployment.

Before admission, 1,176 portable Python tests and 1,081 host discovery tests passed (overlapping suites), as did the C++ tests, linked tokenizer, grant denials and grading controls. Cancellation before reset and at final commit, scope changes, corrupt images, wrong carve, pressure fallback and dirty destinations were fault-tested offline, not injected into production. All three native executables rebuilt byte for byte.

Private evidence is identified by SHA-256; [the reader](../../../research/qwen4/native_session_result.py) replayed the sealed decision and independent row accounting matched. No prompts, token IDs or raw machine logs are published.

| Evidence | SHA-256 |
|---|---|
| Native executable | `3aa7bec74d72427e3ec8cb3548ccb45e34c9a340f14d9bc13f008dc102f29bfa` |
| Plan | `e708a9a1852586c435a86e1826987287f186c187f6ce42732881a99304d6ccb0` |
| Panel | `31f505e4f7034c8da001b8b521dfd800c5ff28f021bd1385c17e018afdee07bc` |
| Metrics | `058698cd128e95d34326347e949c9e4eca3b73660c1ae04b1ec6babc702320d4` |
| Return proof | `3f4594514d3b39e21039a0f9601f5a2a7c88faffec34632b0e53123bdafe11a3` |
| Decision file | `3345dc7656b41c0d17cab06a5ba877fc8bea98510426ff4a5fb32a041a3bfa9b` |

The next useful comparison is different real repairs sharing only a repository prefix, with cold controls and an explicit charge for building the image. No evidence here authorizes cross-process sharing, larger cuts or public routing.
