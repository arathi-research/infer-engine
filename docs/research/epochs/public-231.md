# Public 231 · Two Glimmer coding sessions on one model

[Issue and controls](https://github.com/arathi-research/infer-engine/issues/231) · [Measured bracket](https://github.com/arathi-research/infer-engine/commit/ab74ebd99c7dbeb28775a86c897f9fc34313e9c6) · [Reference and 128K harness](https://github.com/arathi-research/infer-engine/commit/2c1072b293db8ec1bd89a5ead87a8dcc563bc196) · [256K fixture](https://github.com/arathi-research/infer-engine/commit/1662e81245daaa237cdcf75d118a78ecd3951996) · [Portable checks](https://github.com/arathi-research/infer-engine/actions/runs/53250327211)

**Keep the Qwen4 256K serving preset.** One CPU Glimmer process handled two independent 32,768-token slots well inside a 32 GiB worker budget. For a private agent workload, use slot-local prompt reuse and try a four-token history match with at most eight draft tokens. The evidence supports less repeated work, not a general speedup. There was no GPU run or deployment.

## What fit

The test machine has an i7-14700, 64 GB system RAM and a 24 GB RTX 3090. The trial could not see a GPU. Its service limit was **23 GiB, zero worker swap**; the live model occupied a different service. The numbers below include the worker's entire cgroup, not the OS, live service or all file-backed pages. Server high-water RSS is reported separately. Neither is a VRAM measurement.

| Glimmer workload | Slots × capacity | Server peak RSS, GiB | Trial peak, GiB | Verified outcomes |
| --- | ---: | ---: | ---: | --- |
| N-gram 4/16 | 1 × 32K | 15.07 | 15.13 | 2/2 code tasks |
| N-gram 4/16 | 2 × 32K | 15.37 | 15.43 | 4/4 code tasks |
| N-gram 4/16 | 4 × 32K | 15.95 | 15.98 | 8/8 code tasks |
| DFlash-2, smaller physical batch | 2 × 32K | 17.40 | 17.44 | 4/4 code tasks, reproduced |
| Cached OMP, n-gram 4/16 | 2 × 32K | 15.81 | 16.56 | 4 workers and coordinator |
| Cached OMP, n-gram 4/8 | 2 × 32K | 15.78 | 16.46 | 4 workers and coordinator |

The sessions share weights. The second 32K slot added about 308 MiB to the observed peak. Two slots reserved 545.59 MiB of KV at physical batch 512. Without page sharing, two target files total 29.22 GiB before runtime overhead; with two trained drafters that rises to 32.73 GiB. N-gram needs no drafter file. We did not run two model replicas or test an entire 32 GiB host.

Server launch/release intervals overlapped on **both** waves at widths two and four. This does not imply overlapping GPU kernels. Width changed the number of tasks here, so the table is not a speed ranking.

## Clean timing decision

[Matched configuration](https://github.com/arathi-research/infer-engine/issues/231#issuecomment-8289295845): fresh processes, direct I/O, physical batch 128, two 32K slots, Q8_0 KV, flash attention, 8 generation and 16 batch threads, greedy, seed 173. Each of two synchronized pairs contains an edit and a new arithmetic function, with lane order reversed in the second pair. Inputs differ by lane. Prompt reuse is disabled. A solve requires the whole Python module to match the reference AST without truncation or a length stop. No generated code is run. Prompt time is included; process startup is not.

| Arm | Solved | Wave sum, s | Output tok/s | Solves/h | Median edit, s | Median new code, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain before | 4/4 | 54.96 | 3.42 | 262.03 | 20.89 | 27.48 |
| N-gram 4/16 | 4/4 | 56.50 | 3.33 | 254.88 | 13.47 | 28.25 |
| Plain after | 4/4 | 56.83 | 3.31 | 253.37 | 21.72 | 28.42 |

All three used 432 prompt and 188 output tokens, with identical answer digests and no host paging. **−2.73%** verified throughput versus the faster control, inside **3.41%** control drift. The gate required a gain over 5% and larger than drift, with no lost solves or new errors. No win. N-gram helped the edit return sooner, but the new-code answer determined when each pair finished. Two samples per task type cannot establish a population effect. The separate DFlash-2 process between the candidate and closing control was stopped on host page-outs and was excluded, not substituted into the comparison.

| Proposal method, two 32K slots | Edit accepted / proposed | New code accepted / proposed | Rejected |
| --- | ---: | ---: | ---: |
| History 4/16 | 54/96 | 2/32 | 72 |
| History 4/8 | 52/64 | 2/16 | 26 |
| Trained DFlash-2 | 68/90 | 104/150 | 68 |

This second table compares work counts only. The trained block is 16 positions including the first token; the server clamped a request for 16 proposals to 15. The sidecar reproduced the same answers and counts at two 4K slots and twice at two 32K slots. Reducing the physical batch from 512 to 128 cut the 32K target compute reservation from 216.53 to 54.07 MiB, without reducing either slot. DFlash-2's two completed 32K comparisons were disqualified by host reads. Acceptance alone cannot choose the faster decoder.

## Coordinated coding

The [OMP wave](../../../research/glimmer/omp_wave.py) ran four actual read-only workers at width two, then a separate coordinator that could see only a file assembled from their answers. A grade requires a native read call, the expected source, a correct answer in the specified format, and a faithful sorted merge. A private authenticated loopback bridge forwarded only text chat completions to the worker's Unix socket. Each wave started fresh. No user prompts, live endpoint or previous wave's KV state were used.

With prefix reuse off, two workers passed before host pressure interrupted two others. No coordinator and no valid wall comparison. On the first two matching tool follow-ups, the fully cold requests processed 3,099 prompt tokens. Enabling matching-prefix reuse in the worker reduced that to **268**, a 91.35% reduction in input work. Automatic idle-slot backups and the separate RAM cache stayed off.

| Cached Glimmer wave | Calls | Tokens supplied | Reused | Evaluated | Generated | Draft accepted / proposed | Rejected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4/16 | 10 | 14,831 | 11,100 | 3,731 | 705 | 180/912 | 732 |
| 4/8 | 10 | 14,831 | 11,100 | 3,731 | 705 | 174/504 | 330 |

Both passed every read and the blind merge. The smaller cap eliminated 54.9% of rejected draft tokens while giving up six accepted tokens. **74.84% prompt reuse is not a 74.84% wall-time gain.** These are work counts from completed per-request server records, not a sum of overlapping client durations.

The Qwen4 35B-A3B UD-IQ4_XS reference used this same CPU server, direct backbone reads and a separately mapped 10,986.57 MiB per-layer embedding table. It passed both edits but neither new-code continuation (one format failure, one AST mismatch). Its cached OMP run made four correct reads and got the four numeric suffixes right, but used a literal field name instead of the required tag three times and added an extra field once. Zero exact worker answers; the coordinator did not run. The two Qwen4 trials peaked at 19.89 and 21.26 GiB charged, versus 20.55 and 22.68 GiB server RSS including mapped pages. This tests a small, format-sensitive workload, **not** the live Strata + MTP build or general coding ability.

## Retrieval

The [context probe](../../../research/glimmer/context_probe.py) calibrates a synthetic repository near 95% of the requested window using actual tokenizer IDs, checks the low-effort template, then requests three values and a disjoint three-value follow-up. It verifies retained token counts, stopping, and the original token prefix. Context shifting is off. Only one slot receives the long two-turn prompt, even when two slots are allocated.

| Window | Initial tokens | Follow-up reused | Follow-up evaluated | Exact facts | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 calibration | 3,883 | 3,894 | 32 | 3 + 3 | 15.18 |
| 32,768 | 31,128 | 31,139 | 32 | 3 + 3 | 15.72 |
| 131,072 | 124,834 | 124,845 | 32 | 3 + 3 | 16.22 |
| 262,144 | 249,394 | 249,405 | 32 | 3 + 3 | 17.24 |

At 256K the six facts started between tokens 12,607 and 234,407. Both answers ended normally without truncation. N-gram accepted **0/32** proposals across both turns at each of 128K and 256K. The follow-up saved work by reusing the transcript, not by guessing output. Cold prefill on this CPU took hours. This is a retrieval result, not a claim about interactive speed, two simultaneous full windows, or complex long-context reasoning.

The [first 256K attempt](https://github.com/arathi-research/infer-engine/issues/231#issuecomment-8299119522) finished one generation but crossed midnight UTC. Glimmer inserts the current date on every template call. The exact system-prefix check rejected the changed header before sending the follow-up. Neither turn counted. The corrected probe binds the original snapshot day through `chat_template_kwargs.current_date` and checks that the template honored it. On a different day a native 4K run reproduced **both** original prompt and answer hashes and token counts. The table uses a [fresh 256K run](https://github.com/arathi-research/infer-engine/issues/231#issuecomment-8299175514), not the interrupted response.

## Component screens

- **CPU:** after initializing ggml's conversion tables, stock, AVX2 and AVX-VNNI agreed bitwise on all 19,968 rows of each target and drafter gate matrix (width 6,656; seeded Q8_K activation). The first uninitialized row check failed and was discarded. Seven stock/candidate/stock trials on the drafter gave median VNNI time reductions versus the faster flank of 1.08% warm and −0.02% rotating on a P-core, −3.00% and 1.15% on an E-core. One host read invalidated target timing. A row dot does not measure the repacked serving path. Keep stock.
- **SM86:** the host oracle checked 262,144 integer lanes. Both versions lowered to eight signed IDP.4A instructions. Split inline PTX increased total instructions from 48 to 56 and registers from 16 to 17, with no local spills. Code generation only: no GPU execution, profiling or speed claim.

## Controls, exclusions and recovery

The [functional-only policy](https://github.com/arathi-research/infer-engine/issues/231#issuecomment-8288258909) permanently excludes those measurements from speed decisions, even on quiet hosts. It stops above 8 MiB cumulative host paging. Strict timing requires zero host paging through teardown. Both paths stop on worker memory events or swap, host OOM, less than 8 GiB available RAM, less than 16 GiB data free, or timeout. CPU work was serialized and low priority. No swap configuration or global cache setting changed.

- Cold Glimmer mmap and direct controls stopped on 515 and 21 host page-outs. A separate cache read saw 25; a diagnostic mmap attempt stopped at 5,038. Qwen4's initial controls stopped on 71 and 11 page-outs; its functional mmap attempt stopped at 2,264. Direct reads avoided eager backbone mapping while keeping Qwen's lazy tensor mapped. No incomplete attempt received a score.
- An early plain run saw 65 page-ins. The first 512-batch closing control saw three. The first two-slot DFlash-2 load saw 2,084 page-outs and 30 reads; a lean arm stopped on 1,435 page-outs. The two later trained-draft brackets saw 0/15/1 and 496/1/28 page-ins respectively. No combination of clean individual arms across these brackets was used. The standalone fitter does not support a paired sidecar; standalone draft context creation failed without its target.
- The cold OMP wave crossed the diagnostic limit with 453 reads and 1,875 writes. Completed cached waves are functional only. The bound applies to background services as well as the model; a clean worker does not make the host quiet.
- Space recovery removed only re-fetchable compressed layers after digest, materialized-runtime and registry checks, and relocated two redundant installer archives. The model volume regained 20.23 GiB before downloads. Protected assets stayed intact. The loaded NVIDIA kernel module was 580.196.07 versus installed libraries 580.196.11. No GPU reservation, driver repair, model switch or service restart was attempted.

Across 37 trial receipts the minimum host available RAM was 9.71 GiB and minimum free model storage was 20.65 GiB. All workers stayed at zero swap with no cgroup memory events or host OOM. The two completed long probes saw 83 and 37 host page-ins respectively, no writes. At exit the original service invocation still served Qwen4 256K with one 262,144-token slot, zero restarts and zero service swap. The router and both observation services were active.

## Reproduction and evidence

[llama.cpp b13559](https://github.com/ggml-org/llama.cpp/commit/6a72ead8115d17ffe8d37bd32d49cd1135548f96) · [Muse Glimmer 1.5 30B INT4 Q4_K and matching drafter](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) · Qwen4 revision `85a51187d937d87d799be9a10fa30732ee31432c` · [Trial runner](../../../research/glimmer/run_trial.py) · [Bracket scorer](../../../research/glimmer/score.py)

Use `run_trial.py` in a fresh low-priority unit with `MemoryMax=23G`, `MemorySwapMax=0`, a CPU-only executable and an isolated socket. Supply `--exe`, `--weights` and a new `--run` path below the canonical `INFER_DATA_DIR`. Common settings: `--target glimmer --loading dio --threads 8 --batch-threads 16 --kv q8_0 --seed 173`.

- Panel: `--probe panel --slots 2 --window 32768 --ubatch 128 --rounds 2 --draft-max 16`, with `--mode plain`, `ngram`, `dflash` and `plain` in order. Score the two independent plain receipts around each candidate.
- Private OMP: `--probe omp --slots 2 --window 32768 --omp-cache --functional-only --ubatch 512 --mode ngram --draft-max 8 --timeout 1240`. Use the read-only sandbox. Repeat in a fresh unit with cap 16 for the earlier profile.
- Context: `--probe context --functional-only --ubatch 512 --mode ngram --draft-max 8 --rounds 1`. Start with `--slots 2 --window 32768 --timeout 2400`, then one slot at 131072 and 262144. Allow a bounded total `--timeout` including load and teardown (10,200 and 28,800 seconds on the two longest probes). Never increase the window after a failed turn, interruption or timeout.

To reconstruct occupancy from b13559, exclude only the pre-launch `task -1` sampler chain/parameter headers before passing slot lifecycle records to [the interval reader](../../../research/qwen4/deep256_agent_clients.py). Check prompt work against each request's first cached count plus its final prompt evaluation count. Raw logs and model outputs remain private.

| Evidence | SHA-256 |
| --- | --- |
| CPU server | `04402655945f90f8eb9e6faea221d35a4fa02c50ff496bffb31b5a13158b3458` |
| Target | `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` |
| DFlash-2 | `f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2` |
| Clean n-gram decision | `dce53f192bb533ba4a924c527ed273738cc7ddd4c81a759b269265a709e1b3b2` |
| Cached OMP 4/8 | `35d39ef9528485123a2a9660d6e016582e140eafc9b22118df3ff1d12aef5e46` |
| 128K receipt | `474cba0dea21cb68a65672ac1c7c004bf1d6d9527a838d2141e73f573b5cc9bf` |
| 256K receipt, fixed date | `69a9e3275b4521d237399ce04b80576939adb1471d7ecf9a9705f80ae6b8a239` |
| Private manifest, 143 artifacts | `e8b0237f8b6a225d8bfabdbc34762a7ea70ba951551a823aaa24d1e63b22aea8` |
| Offline SM86 inspection | `108dfccec63dc84670f9c4c84e14aa951e11572dfd98b467323d06c010565dc8` |
| Space recovery | `95ce0783a4d49ba417392c6cb044f89e224294ad8a94c2c1b5f4fd298bd36754` |
