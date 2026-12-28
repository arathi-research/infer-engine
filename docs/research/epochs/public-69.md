# Public 69 · Signed K16 with four independent subtrees

[Issue #69](https://github.com/arathi-research/infer-engine/issues/69) · **Retain serving stock; the split mapping passes the offline screen.** It exposes 512 productive producer warps rather than 32 on the common shape, with no stack or local traffic in either compiled kernel. The second launch, global intermediates and extra scale loads need device measurement. This is not a GPU parity or performance result.

## Work partition

[Public 62](public-62.md) preserved the stock floating-point tree but assigned just one warp per tile. The new [producer](../../../research/qwen4/deep256_q8_split.cu) partitions a 16-row, six-column tile over four CTAs of four warps. Each warp computes two adjacent bit-reversed ranks. Each rank still performs four signed 16-weight dots and applies the two scales before each ordered FMA. Four warps exchange paired sums through 2 KiB shared memory and one barrier. Warp zero writes the CTA's eight-leaf subtree. A separate join computes `(p0+p1)+(p2+p3)` over the four planes. There are no atomics. See the [layout contract](../../../research/qwen4/deep256_q8_split.hpp).

The [portable proof](../../../research/qwen4/deep256_q8_split_host.cpp) checked 12 seeded cases, four each at 13, 16 and 19 rows. The last crosses a tile boundary. Packed half scales, extreme signed bytes, both padded columns and tail rows were included. All 262,144 fragment dots matched independent scalar contributions; 114,688 were required zeros. All 4,608 partials and 1,152 outputs were written exactly once with intact guards. Every finite FP32 result matched the original XOR tree bitwise. A left-associated join produced a counterexample. Address and undefined-behavior sanitizers passed. An initial host compilation rejected implicit float-to-half range construction; the tested proof explicitly encodes the binary16 plane before reading it.

## Emitted SM86 code

Pinned Qwen4 35B-A3B IQ4_XS solo 262,144, MTP4, K8V4; [public 59](public-59.md) Q8_0 geometry at K=2048, T=6. Original Strata `3c7556d8b940b6547927767161afed78926ca7e6` build flags for RTX 3090. The [study](../../../research/qwen4/deep256_split_study.py) authenticated the installed archive and both preceding builds. Each producer warp has eight signed `IMMA.16816.S8.S8` sites instead of 128 dynamic operations in the one-warp design. Across the 16 warps this is still 128 operations per tile, 12,288 useful and 4,096 padded integer contributions. The producer has 32 scale multiplies, 32 FMAs and 16 FP32 add sites. The join has four global loads, three adds and one output store.

| Entry | Registers/thread | Static shared B/CTA | Stack B/thread | Local load/store sites | Warp ceiling/SM |
|---|---:|---:|---:|---:|---:|
| Packed stock | 45 | 0 | 0 | 0 | 40 |
| Single-warp K16 | 62 | 0 | 0 | 0 | 16 |
| Split producer | 46 | 2,048 | 0 | 0 | 40 |
| Join | 16 | 0 | 0 | 0 | 48 |

Stock also uses 13,824 **dynamic** shared bytes per CTA. Warp ceilings account for register allocation quanta and CTA limits. They are not measurements of achieved occupancy.

| Output rows | Matrices | Stock warps | Prior K16 warps | Producer CTAs | Producer warps | Join CTAs | Scratch KiB | Intermediate write + read KiB |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 100 | 512 | 32 | 128 | 512 | 24 | 48 | 96 |
| 8192 | 10 | 3,936 | 512 | 2,048 | 8,192 | 384 | 768 | 1,536 |

Four FP32 planes require 16 bytes per output, written once and read once; this is logical traffic, not DRAM bandwidth. The 512-row producer has enough CTAs for all 82 SMs but only 512 warps **on the whole grid**. It does not fill 40 warps on every SM. The producer also has 64 byte-load sites for activation scales. A later device test must compare the complete producer **plus join** to stock, with bitwise output checks before timing. No model query, GPU lease, release or change of serving generation. See [procedure](../../../research/qwen4/README.md).

| Private evidence | SHA-256 |
|---|---|
| Packed census | `71827bb4b67bc765278746dd629f92816dc0cc83d8e9fb4874ede028199bcd96` |
| Prior single-warp build | `a93fb0355a52049bc01d20ce380285d8a58b3c0a62bfbb8b910a2d614ab90be0` |
| Split SM86 image | `d32fe42dfe7e17fcd6074e8773a780819bd88211ea6fed2dbcc8a9daa8dbf670` |
| Sealed build and decision | `568eb6881a10525431ca7ab09fc3167e67219a71aa82acefe0253229218a01e8` |
