# Public 74 · Rolling the cooperative T6 copy

[Issue #74](https://github.com/arathi-research/infer-engine/issues/74) · **Retain stock.** Preventing unrolling produced one copy body with no stack or local traffic. Both T6 kernels still use 54 registers per thread. This fails the 48-register limit and loses one potential resident block at K512 and K2048. Do not send this variant to device timing.

## Matched build

The [study](../../../research/qwen4/deep256_copy_study.py) authenticated the [installed packed inventory](public-59.md), [cooperative staging](public-60.md) and [five-block bound](public-68.md). It applied `#pragma unroll 1` only to the eight-lane cooperative copy, compiled the entire `native_mmvq.cu` translation unit with the installed SM86 fast-math recipe, and rechecked stock on both sides. No launch bounds, compiler register caps or changes to the compute loop. The original image and selected assembly were identical before and after. All 24 packed PTX entries retained the 256-thread maximum and no new launch constraints.

| T6 variant | Registers/thread | Stack bytes/thread | Local load/store sites | Global load sites | Instruction sites, TPR8 / TPR32 |
|---|---:|---:|---:|---:|---:|
| Installed | 45 | 0 | 0 / 0 | 59 | 784 / 800 |
| Cooperative | 54 | 0 | 0 / 0 | 24 | 752 / 768 |
| Five-block bound | 48 | 8 | 1 / 2 | 24 | 752 / 784 |
| Rolled copy | 54 | 0 | 0 / 0 | 16 | 712 / 728 |

Before the barrier, the candidate emits one `LDG.E`, one `LDG.E.U16` and two `STS` sites. These execute in a loop; eight fewer static global load sites than the unconstrained cooperative version is **not** eight fewer executed loads. After the barrier, stock and candidate each have 168 signed DP4A sites, 42 four-dot chains, 42 multiplies, 42 fused adds and six output stores. The TPR8 and TPR32 reductions retain 18 and 30 XOR shuffles and corresponding FP32 adds respectively. Shortening the copy alone did not lower the compiler's peak register allocation.

## Modeled limits, not GPU measurements

The [staging model](../../../research/qwen4/deep256_q8_stage.py) checks 36-byte input records at all eight four-byte phases, including guarded fixtures and 12 finite scale cases. Columns below describe staging per CTA; bank rounds use the emitted 128-bit stock versus 32-bit cooperative stores. CTA ceilings include SM86 register allocation granularity and reserved shared storage.

| K | Threads/row | Stock → rolled global sectors | Stock → rolled shared rounds | Stock → rolled CTAs/SM upper bound |
|---|---:|---:|---:|---:|
| 512 | 8 | 864 → 216–228 | 51 → 48 | 5 → 4 |
| 2,048 | 32 | 3,456 → 864–912 | 204 → 192 | 5 → 4 |
| 4,096 | 32 | 6,912 → 1,728–1,824 | 408 → 384 | 3 → 3 |

The modeled traffic improvement survives, but it does not compensate for failed eligibility gates. No measured occupancy, bandwidth, parity on hardware or throughput claim. The device was hidden, no CUDA runtime probe was launched and the serving model was not switched. Look at compute-side register lifetimes before another staging change, not another forced register cap.

| Private evidence | SHA-256 |
|---|---|
| Stock SM86 image, before and after | `487e08c6c5dc86ad539a362bfffe6de216ad4f18dbaa5c2daaa589a5c56406ca` |
| Rolled SM86 image | `314712daf757e04e2e36beef49e539d43506528e2d2507291e03717b7cc8ff65` |
| Sealed build and decision | `dc2f0a9e7a9ee466ec6a5b3258af0a5f343457af0de216d23ba6fdfe076a9eb7` |
