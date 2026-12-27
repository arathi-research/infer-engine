# Public 62 · Signed K16 with the packed Q8 reduction order

[Issue #62](https://github.com/arathi-research/infer-engine/issues/62) · **Retain stock.** The portable arithmetic and device-hidden SM86 compiler checks passed. The one-warp design exposes very little parallelism on the most common eligible shape. Neither device parity nor latency was measured.

## Why K16 instead of K32?

The [actual packed path](public-59.md) makes four signed DP4As per 16 weights. Two such contributions share a pair of scales, but the contributions belong to different lanes. Combining the integer sums before scaling changes the floating-point tree. The host fixtures exhibited that difference and also caught interpreting the planar weights as interleaved GGUF blocks.

The [kernel](../../../research/qwen4/deep256_q8_k16.cu) maps 16 output rows and six activation columns to a signed m16n8k16 operation. It pads two columns with zero. Each result owner visits the stock reduction leaves in [bit-reversed order](../../../research/qwen4/deep256_q8_k16.hpp): 0, 16, 8, 24, and so on. For each leaf it accumulates four ordered contributions at a stride of 32 chunks. This reproduces the XOR tree for stock lane zero without exchanging 32 partials per output. It retains five pending left subtrees for each of four results per lane.

The [portable oracle](../../../research/qwen4/deep256_q8_k16_host.cpp) checked 12 seeded cases, including full 16-row tiles, 13-row tails, signed byte extremes and finite binary16 scales from subnormals to the largest finite value. All **196,608 integer dots** matched the scalar calculation, including 58,368 required zeros. All **1,080 valid FP32 outputs** matched the independent stock-order reduction bitwise. Fragment ownership, output sentinels, single writes and sanitizer checks passed. This is a finite host comparison, not a CUDA parity result.

## What the compiler emitted

The [first version](https://github.com/arathi-research/infer-engine/issues/62#issuecomment-8113481038) failed the no-local-memory check. Its indexed tree used an 80-byte stack frame with 22 local-load and 15 local-store sites. Naming the pending values explicitly eliminated the frame and **all** local accesses, with the same tile, arithmetic, flags and gates. The corrected image has four static `IMMA.16816.S8.S8` sites, 16 `FMUL.FTZ` and `FFMA.FTZ` sites each, 20 `FADD.FTZ` sites, and no shared-memory storage or intermediate global buffer. Stock and candidate used 45 and 62 registers per thread respectively.

A full tile covers 34,816 weight bytes, a 13,824-byte activation extent and 384 output bytes. Across 128 warp MMA operations there are 12,288 useful and 4,096 padded integer contributions, 12,288 ordered useful FMAs and 2,976 useful tree additions. Counts are not measured transactions or cycles.

| K=2048 output rows | Packed matrices | Stock launched warps | K16 launched warps |
|---:|---:|---:|---:|
| 512 | 100 | 512 | 32 |
| 8192 | 10 | 3,936 | 512 |

Stock launches eight warps per CTA with a grid cap of 82 × 6 CTAs. The candidate launches one warp per 16 output rows. Its per-SM warp ceiling is 16 versus 40 for stock. At 512 rows the entire grid has fewer warps than the 3090 has SMs. The next design should address this before any request for device qualification. See [study](../../../research/qwen4/deep256_k16_study.py) and [procedure](../../../research/qwen4/README.md).

| Private evidence | SHA-256 |
|---|---|
| Packed census | `71827bb4b67bc765278746dd629f92816dc0cc83d8e9fb4874ede028199bcd96` |
| Corrected SM86 image | `352e95ff18298806e3d9c0678b24fd3c9e8b3e98476ff2c4355f2ff3974c39be` |
| Sealed build and host proof | `a93fb0355a52049bc01d20ce380285d8a58b3c0a62bfbb8b910a2d614ab90be0` |
