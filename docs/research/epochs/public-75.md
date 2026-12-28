# Public 75 · Aligned split-K16 activation scales

[Issue #75](https://github.com/arathi-research/infer-engine/issues/75) · **Retain serving stock; advance the aligned producer to device parity.** The offline gates passed. There is no GPU timing or device parity result. Fewer static load sites do not prove a faster kernel or a faster model.

## What changed

The [build](../../../research/qwen4/deep256_scale_study.py) authenticated the [packed inventory](public-59.md) and [original four-subtree split](public-69.md). It generated a second producer from the pinned source with a new symbol and one arithmetic-neutral substitution: an aligned PTX `ld.global.u16` for the low half of each Q8_1 record, instead of assembling two bytes. Each 36-byte record starts at a multiple of four. Positions 2–3 contain the unused sum, not the scale. Both producers link against the **same** join. The installed T6 DP4A kernel is the separate reference, not the baseline for the load-site comparison below.

| SM86 static producer evidence | Original split | Aligned split |
|---|---:|---:|
| Activation byte load sites | 64 | 0 |
| Activation halfword load sites | 0 | 32 |
| All global load sites | 120 | 88 |
| All instruction sites | 768 | 760 |
| Registers/thread | 46 | 48 |
| Static shared bytes/CTA | 2,048 | 2,048 |
| Resident warps/SM upper bound | 40 | 40 |

The 24 word loads and 32 read-only weight-scale loads remain. Both producers contain eight signed `IMMA.16816.S8.S8`, 32 `FMUL.FTZ`, 32 `FFMA.FTZ` and 16 `FADD.FTZ` sites, with one subtree exchange barrier. No stack, local traffic or atomics. The join retains four loads, three ordered adds and one output store. The original image and selected assembly matched before and after the build. The aligned form is at the 48-register cutoff, not below it. A 26.7% reduction in static load sites translated into just 1.0% fewer static instructions overall; neither figure measures executed traffic or time.

## Numerical checks

The [independent reference](../../../research/qwen4/deep256_scale_oracle.hpp) accumulates signed 16-element dots in natural DP4A lane order, then halves the XOR distance from 16 to 1. It records roots 0, 2, 1, 3 before the final two levels. The [host model](../../../research/qwen4/deep256_scale_host.cpp) instead follows split fragment order, loads a native halfword, writes all four scratch planes and joins them. It checks signed extremes, both zero signs, subnormal and maximum finite half scales, cancellation, packed addresses and guards on deterministic synthetic inputs. These are not model outputs.

| K2048, T6 | Matrix count in inventory | Output cells per pass | Scratch cells per pass | Scratch bytes |
|---|---:|---:|---:|---:|
| N512 | 100 | 3,072 | 12,288 | 49,152 |
| N8192 | 10 | 49,152 | 196,608 | 786,432 |

Two poisons per shape gave **104,448 output and 417,792 scratch comparisons** with zero bit mismatches. All 1,536 scale-address checks passed. In each pass the checker rejected a changed zero sign, a missed final scratch write and corruption of both output and scratch guards. A separate AddressSanitizer/UndefinedBehaviorSanitizer build produced identical host witnesses. Portable tests also reject reordered nodes, changed launch geometry, nonzero mismatch counts, changed digests and truncated or duplicate frames.

## Device decision

The [parity-only probe](../../../research/qwen4/deep256_scale_probe.cu) linked the installed packed control, both producers and the shared join. The final executable's SM86 resources matched the objects: 45/46/48/16 registers for stock/original/aligned/join. The first offline packaging attempt passed a redundant argument to the launch descriptor builder. It produced no seal. The corrected build used a fresh directory, verified its inputs and outputs, and did not execute the CUDA binary.

A future owner must obtain a separate admitted window. First require a verified stock graph (64 or 492 blocks, 256 threads, 13,824 dynamic shared bytes) and two ordered graphs with a producer grid of 32×4 or 512×4 and a 24- or 384-block join, both using 128 threads. Under both poisons, require the stock and split outputs to match the host reference, all four scratch planes to match between producers and against the oracle, and inputs and guards to remain unchanged. The [receipt validator](../../../research/qwen4/deep256_scale_study.py) checks actual symbols and rejects a successful process exit with failed parity. Only then consider a **separate** timing study including producer, scratch traffic and join at each shape. The common N512 case is the first decision point. No endpoint, launch lease or deployment was created here.

| Private evidence | SHA-256 |
|---|---|
| Generated aligned source | `667eb865af5d44508ec6087d652967d4a638810828741af8000eb44362ca4815` |
| Aligned SM86 image | `a21fbc954e0df10330de932b2c81eb1861a212d1e65a177a29b95854b32a99a0` |
| Linked comparison executable | `ff04139f3627c434ea1e8a4e81027bcb818345cf89281802ef3441e63923ffba` |
| Sealed build | `d0dc1bb8ecc96ae990c5d8233688086b58ec6239603922a0215ff196507fdb51` |
