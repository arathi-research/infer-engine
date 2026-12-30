# Public 217 · Native recurrent checkpoints in RAM and VRAM

[Issue and gates](https://github.com/arathi-research/infer-engine/issues/217) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/f23a748558e0f99b0ad0efc1d95cd3025f4ba4cf) · [Draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52816823478) · [Locked inputs](https://github.com/arathi-research/infer-engine/issues/217#issuecomment-8231220161) · [Reservation](https://github.com/arathi-research/infer-engine/issues/217#issuecomment-8231237031) · [Release](https://github.com/arathi-research/infer-engine/issues/217#issuecomment-8231432546)

**Keep the device snapshot opt-in. No deployment.** Moving the recurrent state to the RTX 3090 reduced checkpoint time by 83.73% but saved only 271.26 ms across nine repair requests. The slower GPU run cost 1.51% more than the faster RAM control overall. This passed the placement gate, not the end-to-end gate (`placement_lead`). All four workers produced the same answers, and all three distinct repairs passed primary and holdout checks.

## Matched workload

Four independent native processes ran in order A1, B1, B2, A2. A stored the whole checkpoint in RAM. B kept only the recurrent (GDN) payload on the GPU. Both used the same executable, a 512 MiB combined checkpoint budget, Qwen4 IQ4_XS, 40 layers, 262,144-token capacity, 13 CPU workers, 4,096 expert slots, K8V4, verifier prefill and greedy full-head generation. No draft, batched prefill, listener or overlapping workers. The model was configured for 256K; these were not 256K prompts.

Both placements ran the [same save/reuse sequence](../../../research/qwen4/native_gdn_inputs.py) from [public 215](public-215.md). Only the requests and answer identity were reused, not that run's rejected measurements. The linked and host tokenizers agreed on 16,729 input IDs per process with an output ceiling of 5,680. Each of three repairs used the same 16 project files but a different private branch. Full prompts were 1,567, 1,412 and 1,536 tokens. At each cut (8, 384 and 1,240 shared tokens), the first repair saved an image and the next two restored it. This gave six useful hits and 3,264 reused tokens per process.

Two arithmetic resets cleared the image between groups. A revision-only change then missed without transfer or replacement. The return to the original revision hit, bringing reuse to 4,504 tokens with the probe. All 52 requests stopped naturally. The [oracle](../../../research/qwen4/native_gdn_oracle.py) checked every answer, token ID, stop state and committed/pending cursor against the other processes, repeats and the frozen prior digest. After clean handback, the three distinct A1 submissions were graded once. Each passed both checks; this is three solves, not 36 independent repairs.

## Timings

The primary measure is three capture calls plus six sibling lookups and verified restores. It includes allocation, copies, integrity checks, fences and destination comparisons. First prediction and reply times sum the same nine requests. Charged reply adds 672,654,757 ns of checks once per process, including any failures. The 603 visible repair tokens divided by uncharged reply time give the workload rate, including prefill, not decode throughput. Startup, device self-tests, tokenization, HTTP, queueing, resets and revision probes are excluded.

| Worker | Capture ms | Restore ms | Checkpoint ms | First prediction s | Charged reply s | Visible tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 · RAM | 114.519 | 209.472 | 323.991 | 57.571 | 65.328 | 9.326 |
| B1 · VRAM | 20.427 | 32.303 | 52.729 | 58.393 | 66.317 | 9.186 |
| B2 · VRAM | 17.251 | 25.611 | 42.862 | 57.850 | 65.642 | 9.281 |
| A2 · RAM | 117.617 | 211.561 | 329.178 | 58.404 | 66.202 | 9.202 |

The [registered rule](../../../research/qwen4/native_gdn_score.py) compares the slower B to the faster A separately for each metric, using integer nanoseconds before rounding. RAM controls differed by 1.60% on checkpoint time and 1.34% on charged reply, below the 10% limit. Both B runs saved at least 10% on checkpoints. First prediction regressed at most 1.43% and charged reply at most 1.51%, within the 3% limit. Neither B saved the required 5% on charged reply. Two processes per placement cannot establish a consistent slowdown or a server throughput effect.

| Excluded controls | First reset ms | Second reset ms | Revision miss s | Original hit s |
| --- | ---: | ---: | ---: | ---: |
| A1 | 361.994 | 361.934 | 9.387 | 2.447 |
| B1 | 370.787 | 366.984 | 9.670 | 2.485 |
| B2 | 358.540 | 358.081 | 9.410 | 2.420 |
| A2 | 361.916 | 363.292 | 9.417 | 2.454 |

## Transfer and integrity accounting

The [SM86 verifier](../../../engine/gdn_snapshot.cu) stores 65,863,680 recurrent bytes, 16,384 eight-byte integrity tags and one four-byte status word in one 65,994,756-byte allocation. It compares all bytes on capture, checks the immutable source before any destination write and compares the full restored destination against that source. The tags do not substitute for the byte comparison. Both B processes also ran the separate known-good, last-lane mismatch, source corruption and tag corruption controls before timed requests. The remaining state retains full host readback verification. No host GDN shadow is stored in B.

| Shared tokens | A host capture bytes | B host capture bytes | A combined charge bytes | B combined charge bytes |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 66,244,392 | 380,712 | 66,261,742 | 66,392,818 |
| 384 | 69,793,832 | 3,930,152 | 69,812,686 | 69,943,762 |
| 1,240 | 77,874,472 | 12,010,792 | 77,896,750 | 78,027,826 |

Each host restore transferred twice its capture payload. Over the nine repair rows, host payload fell from 1,069,563,480 to 81,608,280 bytes, with another 60 bytes of device verdicts in B. That is 92.37% less checkpoint data crossing the host boundary, not a hardware bus counter. Over all 13 rows including the final hit, A captured 213,912,696 bytes and restored 1,011,399,728; B captured 16,321,656 and restored 89,308,208. Each B copied 658,636,800 bytes device-to-device and read 68 verdict bytes. Peak combined charge grew by 131,076 bytes, exactly the tags and status.

## What to optimize next

Even eliminating every checkpoint call in A1 could save only 0.496% of charged reply time. First prediction occupied 89.04% of uncharged A1 reply time. Subtracting the measured checkpoint calls leaves 57.247 s before first predictions versus 7.084 s afterward. The three groups processed 4,499, 3,747 and 2,035 uncached tokens; their A1 first-prediction totals excluding checkpoints were 24.921, 21.005 and 11.321 s. These totals include reset and other driver work, not just GPU kernels.

Next, separate verifier prefill, expert work and synchronization on the same uncached spans. Preserve the full-head and answer checks: [batched prefill previously failed numerical parity](public-203.md). With checks and post-first work held fixed, the remaining A1 first-prediction interval would have to shrink by about 5.71% to save 5% overall. This is a budget estimate, not a measured improvement.

## Safety and reproducibility

One reservation, no retries. All four processes drained. Across 305 worker observations, minimum free VRAM was 11,878 MiB and minimum available RAM was 56.389 GiB. All 402 host observation intervals were free of warnings. Host swap reads and writes, terminal swap reads, direct and background reclaim, and OOM kills had zero delta. The journal charged 405.216 s. By 408.063 s the original Qwen4 256K service, public answer, router, both monitoring collectors and idle lane were authenticated, inside the 1,320 s cap. An independent check confirmed the fresh generations.

Two independent build directories produced identical native, diagnostic and reference executables. The native worker linked the SM86 verifier without the Strata text generator. All 28 external input pins matched. Five CPU session/layout targets, 275 targeted portable tests and 148 overlapping host tests passed, alongside linked CLI, tokenizer and grader controls and replays of #205, #213 and #215. Both real batches stopped at the denied first grant before admission. [Offline replay](../../../research/qwen4/README.md#native-gdn-placement--public-217) reproduced the sealed result without regrading. Independent row accounting reproduced the transfer totals and all decision gates. Raw host and model evidence stays private.

| Evidence | SHA-256 |
| --- | --- |
| Native executable | `b95026d6bef6db804c87ee76b70618028a002b6141ba994b09cbef7ea9edc4a4` |
| Answer and cursor identity | `b21d03a1e69e4a00be25b07dc90b3ec574df0c07c1cc27d6babe40e419a988d1` |
| Plan | `e34f9fb0876d071b4d045b572f28b755648a2fb6c4aa7386ef2d73dd3cb6685b` |
| Panel | `716fa33ce0241a2360ef21b45fc8042f34b5011061444b31f89031b1c61e112c` |
| Metrics | `3e5c7f5edc188d8634df95b116eaf76d0121e61713cb890f0041c5bafdf4e4c8` |
| Grading | `12adaa4968bf3b17a19c6df25c510b2990e9cf65559356bc3e7c0023b9f30bea` |
| Return proof | `47e74159728097a3f6dade70e9c45fb7978fd1278a4a7d64b4f3d0ade611f198` |
| Decision file | `3aefe956b4ce665517a5bd3bea4653395785d33393fbb45d80534fe94eb8cd40` |
