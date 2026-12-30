# Public 201 · Single-session Qwen4 parity on the RTX 3090

[Issue #201](https://github.com/arathi-research/infer-engine/issues/201) · [Measured controller](https://github.com/arathi-research/infer-engine/commit/ddee52db44a1c779ba67019993a2156563acf564) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52646028810) · [Admission](https://github.com/arathi-research/infer-engine/issues/201#issuecomment-8205067525) · [Release](https://github.com/arathi-research/infer-engine/issues/201#issuecomment-8205152083)

**Short parity passed. Retain the native cursor for the next experiment; keep stock serving.** All four fresh processes returned identical output bytes, committed histories, expert routes, materialized head digests and greedy choices. The model's unforced library repair passed both the primary and independent holdout checks. This is one distinct repair, not four independent solves. No inference speed or long-context claim.

## What ran

One exclusive window, one CLI process at a time: direct verifier A1, native Runtime B1, native Runtime B2, direct verifier A2. Each process reused one session for the five requests below. No listener, draft, checkpoint reuse, retries or answer constraints. The two drivers use different control loops over the **same pinned Strata compute libraries**. This compares the native cursor with the direct verifier, not with the deployed server or an independent kernel implementation.

The [two #199 images](public-199.md) and original private tokenizer fixture were unchanged. All 28 external files matched their recorded metadata and SHA-256, including 11 model and tokenizer assets. Both executable tokenizers reproduced the reference IDs. IQ4_XS, 40 layers, 4,096 GPU expert slots, 13 CPU workers, 262,144-token capacity, greedy selection, prompt width up to eight, decode width one. The longest prompt actually exercised was **1,036 tokens**.

| Request in each process | Prompt IDs | Visible output IDs | Committed inputs | Finish |
|---|---:|---:|---:|---|
| Arithmetic | 56 | 6 | 62 | Stop |
| Private marker | 45 | 10 | 55 | Stop |
| Arithmetic after reset | 56 | 6 | 62 | Stop |
| One-token cap | 56 | 1 | 56 | Length |
| Full-project library repair | 1,036 | 66 | 1,102 | Stop |

The final visible token in the capped request was selected but **not** fed back. The two arithmetic histories matched across the intervening private request, and the marker did not leak. Each process completed all five fences, 245 verifier windows and 1,337 committed input rows. The Q6_K head check covered each complete finite FP32 row of 248,320 scores, not just its maximum. The reference and native executions therefore agreed at 1,337 aligned positions across 5,348 recorded rows. The traces and head files have distinct arm bindings; the 1,184 output bytes were identical.

Each preceding run had to exit, drain and pass the prefix check before the next start. Only after verified public return did the grader evaluate the agreed, unedited B1 submission once against both suites. No failed attempt, partial trace or changed history was included in a grade.

## Host and handback

- The fixed five-second admission observation started with 2,192.8 MiB immediately free and ended with 2,243.6 MiB. No cache preparation or service-policy changes. The minimum sampled available RAM during the four worker brackets was 56.78 GiB; minimum free GPU memory was 11,942 MiB. These are short diagnostic samples, not a long-context cache budget.
- Ten clean outgoing observations and ten after each of four worker exits. The 123 host intervals had a maximum gap of 1.224 s (rounded up). No worker swap or OOM, no host page-ins, page-outs, direct or background scans, or OOM kills through the public answer check.
- The ledger closed completed/restored at 125.810 s; verification of the known public answer finished 128.563 s after the start of the interruption, under the 1,080 s cap. These are maintenance durations, not generation times. Independent checks found a fresh picker and both collectors, one GPU owner, the original 256K preset, an idle slot and lane, and a synchronized deployment.

## Independent replay and limits

The [post-capture audit](https://github.com/arathi-research/infer-engine/commit/28142e18e0d0e74887f6c2b8ccad389944efc95e) replayed the same recorded inputs and outputs, without another GPU grant or another grade. It checked the sealed journal independently of current uptime, all drain samples and arm boundaries, and the original rolling paging policy against the counter trace. The handback digest reproduced. As a negative control, [#197](public-197.md) still showed four incoming pages and failed timing. The measured controller was not changed during the window. 205 focused portable Python tests and 52 host fault-injection tests passed, as did the native CPU, full-head and trace-bridge checks.

**Next decision:** isolate batched prefill at the same expert placement. Preserve this short comparison as the control before testing longer contexts. Clean diagnostics alone do not qualify a speedup, shared state, concurrent agents, or deployment.

| Private proof | SHA-256 |
|---|---|
| Frozen plan (canonical) | `d92388015bba553945af49d7f17ec6c86a8e7478117f87a407ba19a0b69c506e` |
| Interruption ledger | `e140a0a5565f28c01580fc5c33373b775260e2756fcafa1840fbf7621c051bbc` |
| Four-arm capture inventory | `9d82ac3bffa2923e5b8b6b10dbb56f1a5475dc8e24eb7a2180b26a30c91a609d` |
| Identical output in each arm | `394da63051fb7392fbcbd7034f47a357ca0655fcac8d6667cf78a5c0ef6ed3de` |
| Host counter trace | `56dc5e17a1e0d9aecf2368df4f3fa1370f7e9bb7e76e320bc35c5bc283565037` |
| Verified public return | `21ed2fb00319838212e65ee277355181bde46803f593f14a6d5e6f862e011095` |
| Handback proof (canonical) | `a7bb1edebac0a1259b9f540aa6b35e509e0540d9aa39ed2add0fa09c09e02b52` |
| Diagnostic result | `256bf65311102a6ac4d4304a11802af2ae963abb0f653dffa326ee869791f86d` |
