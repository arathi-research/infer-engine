# Public 233 · Glimmer coding and retained contexts on one RTX 3090

[Issue and gates](https://github.com/arathi-research/infer-engine/issues/233) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/17b9c198d0c6c425c104405b5e5e26b47157e23a) · [CI](https://github.com/arathi-research/infer-engine/actions/runs/53320736894) · [Release receipt](https://github.com/arathi-research/infer-engine/issues/233#issuecomment-8311290384)

**Two independent 256K sessions fit on one shared Glimmer target.** Both retained their prompts and answered their follow-ups correctly. For this short four-worker job, sequential DFlash-2 finished first. Use two slots to keep two long conversations resident, not to double cold input throughput. The exact-answer gate blocked the speed comparison with Qwen4. Keep the existing Qwen4 256K default; no deployment.

## Four readers and a blind merge

Each [OMP worker](../../../research/glimmer/omp_wave.py) had to read its own source file once, evaluate a boundary condition and return the file's tag and the integer. A separate coordinator saw only the four findings and had to preserve and sort them. Wall time includes client startup and tools but excludes model loading. Each row used a fresh worker process for inference. Both controls used the production Strata 256K, single-slot, MTP4 recipe on the same GPU, not the public endpoint.

| Profile | Exact readers | Blind merge | Wall, s | Peak active Glimmer slots | Minimum free VRAM, MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| Qwen4 MTP before | 0/4 | Not run | 4.58 | — | 1,957 |
| Glimmer 1 × 256K DFlash-2 | 4/4 | Pass | 7.47 | 1 | 5,287 |
| Glimmer 2 × 256K n-gram 4/8 | 4/4 | Pass | 13.58 | 2 | 5,327 |
| Glimmer 4 × 128K n-gram 4/8 | 4/4 | Pass | 13.36 | 4 | 5,269 |
| Qwen4 MTP after | 1/4 | Not run | 4.58 | — | 1,957 |

Qwen4 got the numeric threshold right eight times. Seven replies began with the literal field name instead of supplying just the required tag and number. Neither control produced four admissible findings. Their shorter times omit the merge and **cannot** be used to calculate a speedup or control drift. This is a narrow instruction-following result, not a coding leaderboard.

Every Glimmer profile completed ten requests, with 14,827 prompt tokens and 701 generated tokens each. The single-slot run reused 12,441 input tokens, the pair 11,100 and the four-slot run 8,418. Server timestamps showed 8.52 s with two active requests in the pair and 8.15 s with all four active in the wider run. Slot activity does not demonstrate simultaneous kernel execution.

### Separate code diagnostics

Two synchronized, uncached waves of edits and new functions followed the OMP work. The grader compared the entire Python syntax tree without executing the answers. Rates include prompt processing. Width changes the task count; the decoder and cache also differ, so these rows do not isolate an n-gram or DFlash speedup.

| Glimmer profile | Exact tasks | Output tokens | Wall, s | Aggregate output tok/s | Draft accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: |
| DFlash-2 solo | 2/2 | 94 | 0.538 | 174.68 | 86/120 |
| N-gram pair | 4/4 | 188 | 3.171 | 59.29 | 54/80 |
| N-gram four | 8/8 | 376 | 6.180 | 60.85 | 108/160 |

## Independent long sessions

Each profile was reloaded. Every slot received its own near-95% prompt, with separate facts at different depths. The first turn requested three facts and the second requested three different ones while preserving the original token prefix. Times cover the entire synchronized wave, not a sum of overlapping client durations. No truncation. All seven lanes passed both turns.

| Glimmer profile | Cold tokens per lane | Exact facts | Cold wave, s | New prompt tokens on follow-up, all lanes | Follow-up wave, s | Minimum free VRAM, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 262,144 DFlash-2 | 249,394 | 6/6 | 307.65 | 32 | 0.65 | 5,285 |
| 2 × 262,144 n-gram 4/8 | 249,152–249,394 | 12/12 | 607.04 | 65 | 1.40 | 5,331 |
| 4 × 131,072 n-gram 4/8 | 124,701–124,834 | 24/24 | 505.45 | 131 | 1.66 | 5,269 |

The [server records](../../../research/glimmer/gpu_evidence.py) and [client counts](../../../research/glimmer/context_probe.py) reconciled on every turn. Both multi-slot profiles showed overlapping request lifetimes at their full width on **both** waves. All follow-ups reused the first prompt plus eleven tokens of history. The second 256K request was already assigned a slot but waited **298.74 s** from launch to its first prompt batch. Warm reuse, not parallel prefill, explains why both follow-ups could finish in 1.40 s. This does not test completely full windows or arbitrary repository edits.

## Reproduction and limits

- One 24 GiB RTX 3090, driver 580.196.11 after reboot, i7-14700, 64 GB system RAM. [llama.cpp b13559](https://github.com/ggml-org/llama.cpp/releases/tag/b13559), CUDA 12.8 build. All 53 target layers and, for DFlash, all six drafter layers on CUDA. Q8_0 keys and values, flash attention, 2,048 logical and 128 physical batch, 8 generation and 16 batch threads. Separate slot caches, prompt reuse on, extra RAM cache off. The trained block permits 15 proposals; history lookup matched four tokens and proposed up to eight.
- [Muse Glimmer 1.5 30B INT4 Q4_K](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa), target SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`, drafter `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2`. Qwen4 executable `154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3`.
- [First attempt](https://github.com/arathi-research/infer-engine/issues/233#issuecomment-8310629380): the interactive OMP executable was replaced during the solo wave. The input check stopped the window before launching the pair. The failed journal was preserved, stock and public generation verified, and its partial results excluded. The complete comparison used a private read-only snapshot of the **original** OMP bytes, SHA-256 `22128f20eaf1b28b6970877548485120ce33061d40ef842622f4d532785d0b4e`. No extra reboot or time extension.
- The complete reservation lasted 1,652.523 s. Across 1,650 host samples: no swap, OOM or coverage violation. Minimum available RAM 41.37 GiB, minimum free VRAM 1,957 MiB across all arms. All eight workers drained. The original model and router restarted, both observers returned, authenticated generation passed and the GPU reservation was released. First reservation through final public verification: 2,140.010 s of 5,400 s.
- Single bracket, no confidence interval. The predeclared requirement was an exact wave on both controls and the candidate, then a gain above 5% and above drift. No candidate can satisfy it here. A follow-up should test a less ambiguous output contract on **both** models before comparing speed. Do not rescore the failed answers as passes.

Private journal SHA-256 `d6e6d71b7f7d67905cbac16c21bf8895a5d4269e18808687547cb7f39fc02785`; replayed decision `eb01c5b8ea76f77de331861801d24b9dcaf1b7fc28c080d33b566fa405e00c25`. No raw model responses, prompts or machine logs are published.
