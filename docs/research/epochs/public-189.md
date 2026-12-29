# Public 189 · Generate text from our own Qwen4 executable

[Issue #189](https://github.com/arathi-research/infer-engine/issues/189) · [Roadmap](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8196645645) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/ae456ba4410a546257b36e76e0088300928d4fee) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52594633145) · [Handoff](https://github.com/arathi-research/infer-engine/issues/189#issuecomment-8197061496)

**Functional result: four exact matches. Qualification: blocked.** One independently linked `infer-engine` process generated both expected answers, repeated the first after a different request and respected a one-token limit. The enclosing window rejected a host paging warning. No passing decision, speed comparison, deployment or change to the default.

## What ran

The [C++ CLI](../../../engine/main.cpp) owns text framing, byte BPE, weight and PLE setup, session lifetime, expert placement, prompt windows, the generation cursor and stop handling. It links [Strata's pinned compute libraries](https://github.com/alesha-pro/Strata/tree/3c7556d8b940b6547927767161afed78926ca7e6), including the verifier, quantized CPU kernels and CUDA kernels. It does **not** link the upstream application object or call a model server. The link map and symbol table showed a single entry point, our runtime and the core verifier. The binary contained 47 SM86 CUDA images. This is independence from the upstream application, not yet from its compute backend.

One RTX 3090, Qwen4 35B-A3B IQ4_XS 40-layer trunk, native PLE, K8V4, one session configured for 262,144 tokens, 4,096 GPU expert slots and 13 CPU workers. Greedy, reasoning off, no draft. The worker ran under the exclusive device lease with no inference listener. The original picker was stopped only inside the isolated handoff.

## Exact-answer controls

The [controller](../../../research/qwen4/run_native_smoke.py) bound expected answers and token IDs using the installed reference tokenizer before device admission. It compared each independent request's text, IDs, counts, finish reason and end marker. The repeated request brackets the distinct task, not a second process start.

| Request in order | Input tokens | Visible output tokens | Finish | Check |
| --- | ---: | ---: | --- | --- |
| A · arithmetic with prescribed formatting | 56 | 6 | stop, 248046 | Exact |
| B · keyed lookup | 61 | 3 | stop, 248046 | Exact, distinct from A |
| A · reset and repeat | 56 | 6 | stop, 248046 | Identical to first A |
| A · one-token limit | 56 | 1 | length, no stop ID | Exact first token of A |

The native worker exited 0. Offline replay of its four JSON lines against the frozen oracle also passed. The native tokenizer matched 10 framed and three raw reference cases, including control-looking content, Unicode and leading whitespace. Three independently derived token digests matched as well. Raw input round-tripped at 131,072 and 262,143 tokens; generation rejected inputs filling the entire 131,072- or 262,144-token context before CUDA. These are **input** tests, not long-prompt generation or model-quality results.

## Why the window was rejected

The host recorded one 4,096-byte swap-in between the baseline and the first stock drain sample, **before the native process started**. The counter then remained unchanged through the worker and return. This does not identify which process caused the read. The 52 host observations recorded zero swap-outs, zero OOM kills and no hard violations. Five worker observations saw at least 11,956 MiB free VRAM and 57.04 GiB available host RAM. The worker cgroup recorded no swap or OOM. Sampled minima are not continuous peaks.

The controller exited nonzero with `rejected, restored`. No latency, tokens/s or throughput comparison is admissible. There was one reservation, no rerun and no relaxed guard. The original 256K model, router and both collectors returned under verified new generations. An authenticated public completion stopped normally with the expected content, followed by an idle slot and idle GPU lane. Keep the original serving preset. Next compare native per-position outputs with the reference at prompt-window and state-reset boundaries before optimizing prefill or introducing shared checkpoints.

## Reproduction and evidence

[Build instructions](../../../README.md#build-and-run-the-standalone-engine). Run `make -C engine test`; with the matching pack and reference Python dependencies run `python3 -B engine/test_cli.py "$BIN" "$PACK"` and `python3 -B engine/test_tokenizer.py "$BIN" "$PACK" "$STRATA_SRC"`. From `research/qwen4`, run `python3 -B -m unittest test_native_smoke test_native_worker`. The live reservation is spent. The private evidence includes the raw outputs and owner receipts; only digests are published.

| Artifact | SHA-256 |
| --- | --- |
| Frozen plan, canonical JSON | `3e20f335118363489b0aa9e3e700ee8e98014117b4148e0a709e8034adbc0c56` |
| Native executable | `04f0106bee80caf0ecda74fb0004156b8fdcc90b4a71c19f652a16cd62641eb1` |
| Link map | `87c282e98d12768e150f4ac0754436f8d7712e3886f204e1f5686c575a1ecd30` |
| Reservation journal | `26448434b66a29c9df2d7490a0d89a39b1a30cef14c57ff19137310d57b7ae44` |
| Stock drain samples | `7210b932fca02daebbcb77a22e57ebdc983d0e49f5b7c6d39a09510690cb219e` |
| Worker output, JSON Lines | `bbc108612fd6ed77aa57694ca17d382787eaac19eb206cd0a04099b87b31b538` |
| Worker safety samples | `2de1cfb8f665d6461968cb4685032eb1634a98d8e71d6c8f89ab5c0231d8e3d2` |
| Host paging | `3fb05e529854b98e14595ccc6cae197d2ec81715f67ed9655b9d2ae24e9e443a` |
| Verified public return | `186b8e020f4d7a38cb8c80e6b61fe487611b976d3aaaaf0adc91b614386900b6` |
