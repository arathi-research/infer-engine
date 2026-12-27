# Public 59 · Packed projection census

[Issue #59](https://github.com/arathi-research/infer-engine/issues/59) · **Retain as an offline input.** No new forward pass or timing. Qwen4 35B-A3B IQ4_XS solo, 256K K8V4, MTP4, 13 pool workers. The engine is the installed SM86 build of `3c7556d8b940b6547927767161afed78926ca7e6`.

## What the loader actually packed

The pack index gives the arena geometry, not necessarily the native weight type. We reconciled the GGUF descriptors against the pack index and the original [public 49](public-49.md) loader log. Across 40 layers there are three shared-expert projections per layer, plus three projections in each of 30 recurrent layers or four in each of 10 attention layers. This scope excludes routers, routed experts, embeddings and the head.

| Native type | K → N | Matrices | Total MiB |
|---|---:|---:|---:|
| Q8_0 | 512 → 2048 | 40 | 42.5 |
| Q8_0 | 2048 → 512 | 100 | 106.25 |
| Q8_0 | 2048 → 8192 | 10 | 170 |
| Q8_0 | 4096 → 2048 | 40 | 340 |
| Q5_K | 2048 → 4096 | 30 | 165 |
| Q5_K | 2048 → 8192 | 30 | 330 |

**190 of 250 matrices**, 690,749,440 bytes (658.75 MiB, logged as 658.8), were packed Q8_0 in place. These use a planar signed-byte array followed by binary16 scales, not interleaved 34-byte GGUF records. The remaining 60 Q5_K matrices are not candidates for this path. Bytes describe the stored matrices, not traffic.

## Which verifier width matters?

We replayed all 24 request cuts, counting only 16 short and six long coding requests. Warm-up and terminal tool traffic are excluded. At verifier maximum width eight, each logical width-12 window becomes two physical width-six groups. An independent pass over layer-zero route records reproduced the physical histogram.

| Width | Logical windows | Physical groups |
|---:|---:|---:|
| 1 | 34 | 34 |
| 2 | 1 | 1 |
| 3 | 2 | 2 |
| 4 | 236 | 236 |
| 6 | 806 | 818 |
| 12 | 6 | 0 |

T6 accounts for 818 of 1,091 groups (75.0%). These are **not CUDA dispatch counts**, nor a fraction of execution time. The installed archive member and standalone object matched. Its T6 kernels for 8 and 32 threads per row both have 45 registers per thread, 168 signed DP4A sites, 84 shared-load sites, 15 shared-store sites, and no stack or local traffic. The kernels use dynamic shared memory. The pre-barrier copy uses scalar word loads, low-half scale loads and paired 128-bit quant stores. Target the activation copy at K=512, 2048 and 4096; keep the arithmetic and layout unchanged.

## Reproduction

Run the [census](../../../research/qwen4/deep256_packed_census.py) with the sealed capture as specified in the [research guide](../../../research/qwen4/README.md). Header-only accounting, coding cuts and SASS classification matched on repeat. Negative cases included duplicate or missing matrices, swapped geometry, overlap, mismatched loader summaries, incorrect splits and spill evidence. No deployment or GPU timing is authorized by this result.

| Private evidence | SHA-256 |
|---|---|
| GGUF header | `e327f24786bbdf29b5170cf8172ea687b7b480aff7b9f215530e8272043d0775` |
| SM86 image | `487e08c6c5dc86ad539a362bfffe6de216ad4f18dbaa5c2daaa589a5c56406ca` |
| Sealed build and census | `71827bb4b67bc765278746dd629f92816dc0cc83d8e9fb4874ede028199bcd96` |
