# Public 213 · Native checkpoints across distinct project repairs

[Issue and gates](https://github.com/arathi-research/infer-engine/issues/213) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/c7edd5dc0736dc649d087a22c7c0f9ad18eed88f) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52786308636) · [Locked inputs](https://github.com/arathi-research/infer-engine/issues/213#issuecomment-8226542090) · [Reservation](https://github.com/arathi-research/infer-engine/issues/213#issuecomment-8226595476) · [Release](https://github.com/arathi-research/infer-engine/issues/213#issuecomment-8226763244)

**Retain the native checkpoint path for further research. No deployment.** The slower checkpoint run cost 38.286 s versus 72.365 s for the faster cold control, **47.1% less** for the same 11 verified repairs. Unlike [public 205](public-205.md), none of the six requests within either project repeated a task. The savings came from skipping shared input work, not from reusing answers or a demonstrated increase in decode speed.

## Matched comparison

Four fresh native processes ran in order A1, B1, B2, A2, one at a time on the RTX 3090. All used the unchanged #205 executable, its 28 external pins and the same Strata compute libraries. IQ4_XS, 40 layers, 262,144-token capacity, 13 CPU workers, 4,096 fixed expert slots, K8V4, greedy full head, 512 MiB image budget. No draft, batched prefill, placement change, concurrency or listener. The longest actual prompt was **1,067 tokens**.

Each process received all six library repairs, an arithmetic reset, then all six telemetry repairs in fixture order. Each project had two local, two direct and two transitive tasks. Full project files and the original task prompt; no feedback, answer constraints or retries. Output caps were 512 per repair and 24 for the reset, 6,168 in total against the session limit of 8,192. All 13 responses stopped naturally in every process.

The linked and host tokenizers agreed on every input. The [fixture](../../../research/qwen4/native_repair_inputs.py) found the last common eight-token boundary at or before the end of the project files. Each repair had a distinct private branch and suffix. A rebuilt the prefix and suffix with exactly the same segmentation as B. B saved an image on the first repair and restored it for the next five. The reset invalidated the first image before the second project.

| Project | Shared tokens | Private tokens per task | Verified | A: median cost | B: median cost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Library | 744 | 287–323 | 6/6 | 43.574 s | 22.407 s |
| Telemetry | 512 | 169–220 | 5/6 | 29.692 s | 15.427 s |

Project costs include the first save when applicable and each task's checks. The inter-project reset is charged only in the full totals below.

## Cost and quality

The primary cost is the sum of all 13 in-driver elapsed times, including resets, capture, restore, readback and failed attempts, plus **2.753526 s** for checking all 12 distinct submissions. The [oracle](../../../research/qwen4/native_repair_oracle.py) checked each unedited A1 answer once after exact agreement and authenticated service recovery. Each arm pays that same measured checking cost. Load time, tokenization, HTTP and queueing are excluded. Verified repairs per hour is an extrapolation from each short run, not sustained throughput.

| Process | Library | Reset | Telemetry | Total charged | Verified/h |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 · rebuild | 42.776 s | 0.356 s | 29.233 s | 72.365 s | 547.2 |
| B1 · save/reuse | 22.443 s | 0.363 s | 15.481 s | 38.286 s | 1,034.3 |
| B2 · save/reuse | 22.372 s | 0.364 s | 15.374 s | 38.109 s | 1,039.1 |
| A2 · rebuild | 44.371 s | 0.369 s | 30.151 s | 74.892 s | 528.8 |

The slower control cost 3.49% more than the faster one, inside the 10% noise limit. B1 and B2 saved 47.09% and 47.34% against A1, both above the required 10%. Both projects had verified solutions. The [decision](../../../research/qwen4/native_repair_result.py) was `lead`. Two workers per mode provide a repeatability check, not a population confidence interval.

| Median in-driver latency | A: rebuild | B: save/reuse |
| --- | ---: | ---: |
| First task, first prediction | 4.992 s | 4.989 s |
| First task, reply | 5.999 s | 5.997 s |
| Sibling, first prediction | 4.906 s | 1.449 s |
| Sibling, reply | 6.142 s | 2.489 s |

These are pooled medians across both projects and workers: four first tasks and 20 siblings per mode. The first-task differences are too small to establish a benefit or isolate capture overhead. Every image creation was paid for in the measured run.

All 13 rows agreed across workers on visible token IDs, decoded text, stop and finish state, committed position and pending token. The sole failed repair was the direct telemetry task `rollup_failures`; both primary and holdout failed in the identical answer. This is **12 distinct tasks**, not 48 independent solutions. These are public fixtures, not an unseen codebase evaluation. Matching outputs and cursor state do not prove equality of every intermediate score.

## Memory, recovery and replay

Each B process had exactly ten hits, skipping 6,280 of 10,588 prompt tokens. No A hits or transfers. Each B captured 144,194,384 device bytes in total and transferred 1,441,943,840 bytes for restores including verification readbacks. Peak retained image charge was 73,212,510 bytes (69.82 MiB). Only one image was retained at a time.

All four workers drained. Across 227 worker observations, minimum free VRAM was 11,892 MiB and minimum available host RAM was 56.489 GiB. The 300-sample host observer reported no warning. Full-window swap reads, writes, direct and background reclaim, and OOM kills all had zero delta. The journal charged 302.679 s. Original Qwen4 256K serving policy, public answer, router, both pollers and idle lane were verified by 305.422 s, below the 1,320 s cap. One admission; no interruption or retry of the comparison.

Before admission, 225 targeted portable tests and 148 overlapping host tests passed. The linked binary rejected both ungranted batches; positive, broken and near-miss controls exercised 49 primary and 36 holdout cases. After return, [offline replay](../../../research/qwen4/README.md#distinct-native-project-repairs--public-213) reproduced the sealed decision without grading again. Independent row accounting reproduced the charges, rates and gate. Raw prompts, answers, tokens and machine receipts stay private.

| Evidence | SHA-256 |
| --- | --- |
| Native executable | `3aa7bec74d72427e3ec8cb3548ccb45e34c9a340f14d9bc13f008dc102f29bfa` |
| Plan | `c3fa4f918f874966afcc4a6bda215fa15612e18c35d40e096f560ebdc8eec578` |
| Panel | `d91b246dde70206d32abef307fe8fa9be83612977364f34906be433de233c726` |
| Metrics | `6dc4a0c16f02ac96b2f1d0c729d78081b798333346140e5b0caf618704bf833a` |
| Return proof | `0543a0c07462c06becdb0fb5b28c9591dee3173f04e8209a7187c43a9668d6b9` |
| Grading receipt | `3877b85ccb00e1e5e896bc9610fb48d6ff9a9d33cf0f319b5de1ae40d261868d` |
| Decision file | `d7c85601fc15183152bfabbeca7846a24dedc97149837f01c4fbe50e9f39f185` |

Next test: measure where capture pays for itself as file-prefix length and the number of siblings vary, including a one-off request and a changed revision that must miss. Keep this isolated until those boundaries are known. This run does not qualify public routing, cross-process sharing or long-context performance.
