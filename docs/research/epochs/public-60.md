# Public 60 · Eight-lane activation staging

[Issue #60](https://github.com/arathi-research/infer-engine/issues/60) · **Retain stock.** The copy gets less scattered, but the compiled kernel needs 54 registers per thread instead of 45. That exceeds the preregistered residency bound for two of the three input widths. No device test or latency estimate.

## What changed

[Public 59](public-59.md) identified the packed Q8_0 verifier path. The [overlay](../../../research/qwen4/deep256_q8_stage.py) changes only the activation copy for SM86 and T6. Eight lanes copy the eight words of one Q8_1 record with scalar PTX. The first lane converts its low-half scale. The packed weight planes, shared-memory layout, grid, 256 threads, barrier and arithmetic are unchanged. The [study](../../../research/qwen4/deep256_stage_study.py) compiles a private copy of the complete native MMVQ translation unit with the original fast-math flags from `3c7556d8b940b6547927767161afed78926ca7e6`.

## Static screen

| K | Shared B/CTA | Stock sectors | Eight-lane sectors | Stock → eight-lane bank rounds | Stock → eight-lane CTA bound/SM |
|---:|---:|---:|---:|---:|---:|
| 512 | 3,456 | 864 | 216–228 | 51 → 48 | 5 → 4 |
| 2048 | 13,824 | 3,456 | 864–912 | 204 → 192 | 5 → 4 |
| 4096 | 27,648 | 6,912 | 1,728–1,824 | 408 → 384 | 3 → 3 |

Sectors are **per-instruction 32-byte requests summed over the CTA** for activation staging, including scales. Ranges cover all eight alignments permitted by the 4-byte ABI. They do not measure unique bytes, cache misses, DRAM transactions or time. The modeled quant and scale planes matched byte-for-byte, with source, bounds, guard, single-writer and signed-zero checks.

The stock compiler already vectorizes each record's shared quant writes into two `STS.128` stores. Splitting each into four 128-byte service partitions, plus one scale store, gives 17 bank service rounds per 32 records. The candidate needs eight full-warp word stores and eight masked scale stores: 16 rounds. The much larger sector reduction is **not** a corresponding shared-memory improvement.

The two T6 kernels retained 168 signed `IDP.4A` sites in 42 four-op chains, 42 contracted adds and 18 or 30 XOR shuffles (8 or 32 lanes per row). No local loads, stores or stack. Registers round to 48 versus 56 per thread in 256-register warp quanta. With 65,536 registers, 100 KiB shared memory and a 1 KiB CTA reservation, the register limit drops before shared memory binds at K=512 and 2048. These are upper bounds, not measured occupancy. A new hypothesis would need to stay at or below 48 registers without spilling.

## Evidence

The first full compile exceeded the default 180-second host limit. No partial object was scored. The fresh run used a longer compiler deadline only. The stock object was disassembled before and after the private build with identical images and instruction listings. Independent range and bank-partition counts agreed with the simulation. See the [run instructions](../../../research/qwen4/README.md).

| Private evidence | SHA-256 |
|---|---|
| Stock image, both inspections | `487e08c6c5dc86ad539a362bfffe6de216ad4f18dbaa5c2daaa589a5c56406ca` |
| Eight-lane image | `cad780d17ccd836e49a704342eda96c471e6f0c4b1ad06954f0d5b6ae91ebe32` |
| Sealed build and model | `69a719ee6f22ac2f0975ef4a8cf16118ed5a3fff2bae5d2287c935ec0701052f` |
