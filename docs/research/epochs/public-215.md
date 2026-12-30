# Public 215 · Native checkpoint payback by prefix and sibling count

[Issue and gates](https://github.com/arathi-research/infer-engine/issues/215) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/9df65f28aed56c2eed26f21172284b0efdf03f9c) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52810346490) · [Locked inputs](https://github.com/arathi-research/infer-engine/issues/215#issuecomment-8230190472) · [Reservation](https://github.com/arathi-research/infer-engine/issues/215#issuecomment-8230232620) · [Release](https://github.com/arathi-research/infer-engine/issues/215#issuecomment-8230461379)

**Blocked for timing and quality. No deployment.** All four workers produced identical answers and cursor states. A revision-only change missed twice and returning to the original revision hit twice. A single 4 KiB host swap read during the last cold control failed the registered quiet-host rule. Neither worker nor coordinator counters recorded a swap read. The run establishes cache behavior, not when a checkpoint saves time.

## Matched repairs

[Public 213](public-213.md) measured five siblings per saved project. This comparison varied the amount saved for the *same* three repairs, measuring the first request alone, then adding one and two distinct siblings. The [fixture](../../../research/qwen4/native_payback_inputs.py) combined eight library and eight telemetry files in that order. The three tasks used distinct private branches: local library, direct telemetry and transitive library. Full prompts were 1,567, 1,412 and 1,536 tokens, respectively. Neither the files nor the task instructions changed between cuts. The largest common eight-token boundary inside the file inventory was 1,240. No task text was cached.

Four fresh native processes ran in order A1, B1, B2, A2 on one RTX 3090. All used the unchanged #213 executable and 28 matching external inputs: Qwen4 IQ4_XS, 40 layers, 262,144-token capacity, 13 CPU workers, 4,096 fixed expert slots, K8V4, greedy full head and a 512 MiB process-local image budget. No draft, batched prefill, concurrent workers or listener. A rebuilt each prefix and suffix with the same segmentation as B. B saved the first prefix and restored it for the next two repairs. Arithmetic resets cleared the image between groups.

Every process completed 13 requests: nine repair rows, two resets and two revision probes. The host and linked tokenizers agreed on all 16,729 input IDs per worker. Output limits were 512 per repair or probe and 24 per reset, 5,680 total. All 52 responses stopped naturally. The [oracle](../../../research/qwen4/native_payback_oracle.py) found no difference in token IDs, decoded text, finish and stop state, committed position or pending token across processes or repeated instances of each task. This checks three distinct tasks, not 52 independent solutions. It does not establish that the generated repairs were correct.

## What the checkpoint transferred

Both B processes reported exactly these byte counts. A restore includes uploading the captured device data and reading it back for verification. The retained charge also includes host-only state and metadata.

| Shared tokens | Device capture (bytes) | Retained (bytes) | One verified restore (bytes) |
| ---: | ---: | ---: | ---: |
| 8 | 66,244,392 | 66,261,726 | 132,488,784 |
| 384 | 69,793,832 | 69,812,670 | 139,587,664 |
| 1,240 | 77,874,472 | 77,896,734 | 155,748,944 |

Across these three cuts, device bytes fit **66,168,872 + 9,440 × shared tokens** exactly. The fitted fixed part accounts for 84.97% of even the largest capture. This is a byte-count observation, not a measured time penalty or a claim that the fixed part can be discarded. A useful next diagnostic is to identify which state makes up those bytes and what must be transferred for exact restoration.

Each B process skipped 3,264 input tokens across six sibling hits. The final probes repeated the last request, changing only the revision and then restoring the original revision. The miss neither transferred nor replaced the retained image. The return restored the 1,240-token prefix with readback, bringing the process total to seven hits and 4,504 reused tokens. Each B captured 213,912,696 bytes and transferred 1,011,399,728 restore bytes including the probe. Peak retained charge was 74.29 MiB. Neither A process hit, captured or restored any bytes.

## Why there is no break-even result

The [scoring rule](../../../research/qwen4/native_payback_score.py) charges the first save, all included repairs and their measured primary and holdout checks, including failures. It excludes resets, revision probes, startup, tokenization, HTTP and queueing. It requires two verified tasks overall, one in the cell, and at most 10% spread between cold controls. Both B costs must beat the faster A for strict payback, or save at least 10% for useful payback. Each threshold has to hold through the third task. The primary cell was three tasks at the largest cut.

Of 448 host observation intervals, one reported a swap read between 355.913 and 356.915 s after the observer baseline, inside A2. The rolling safety policy issued a warning, not a hard violation. The stricter full-window rule nevertheless requires zero reads. Every live worker cgroup reported a zero swap limit, usage, reads and writes. The coordinator's terminal scope also recorded zero reads. The [scope trace](../../../research/qwen4/native_paging.py) places the read outside that terminal but cannot identify its source. Host swap writes, direct and background reclaim, and OOM kills all had zero delta. There is no basis to assign a latency effect to that page or subtract it retrospectively.

The ledger rejected the comparison; the sealed outcome was `return_review`. No grading started and no check times exist. All nine cells are **unscored**, not losses. No first-token latency, reply cost, throughput, verified count or threshold qualifies. Do not mix these workers with a different control or infer performance at 256K from the configured capacity.

## Recovery and replay

All four workers drained. Across 342 worker observations, minimum free VRAM was 11,942 MiB and minimum available host RAM was 56.478 GiB. One admission, no retry. The journal charged 450.878 s. The original 256K service, public answer, router, both collectors and idle lane were verified by 453.587 s, inside the 1,320 s cap. An independent check confirmed the fresh service generations.

Before admission, 250 targeted portable and 148 overlapping host tests passed. Both actual request batches were denied without a grant. Grader controls covered 49 primary and 36 holdout cases, not the model submissions. After handback, [offline replay](../../../research/qwen4/README.md#native-checkpoint-payback--public-215) reproduced the decision without grading. Independent row accounting verified the hit positions, transfer totals, changed-revision miss and return, and the warning's monotonic interval. Raw answers, token streams, prompts and host traces remain private.

| Evidence | SHA-256 |
| --- | --- |
| Native executable | `3aa7bec74d72427e3ec8cb3548ccb45e34c9a340f14d9bc13f008dc102f29bfa` |
| Plan | `ab67d02d260e99c77d224cdd03afd7e67753ca760e128904c69ea3a525b56e3b` |
| Panel | `6433318442cafb311c6d0014dabb7b2a0c6041ab6186dbbc6856fd2da432efb4` |
| Metrics | `b57880905a1579b6d68ffeaac9117bd91140406fd8c1b7af8a0b12581e403815` |
| Return proof | `d47f1e30ff5452bf1b0df45cc23e33d799489e3e436a3593f66e7e6e2e87acb6` |
| Decision file | `e5f4a04b58aaad53ff295acd9afeee623af9b396a36874036b6739d5bcf96ed2` |
