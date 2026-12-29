# Public 109 · One SM86 launch for two shared Q8 projections

[Issue #109](https://github.com/arathi-research/infer-engine/issues/109) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/0a0174b846e2661d1c27c856cd1ec1f7f7124cd0) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52433690170)

**Retain.** The paired kernel clears the static screen: one launch instead of two, 40 registers per thread, no spills and the same six-block ceiling. It does not reduce bytes. Device parity and performance are unmeasured.

## Which work could be paired?

This is the **shared** expert, not the routed IQ4_XS / Q4_K fused path in [public 52](public-52.md). The [public 59 census](public-59.md) and its [role map](../../../research/qwen4/deep256_packed_census.py) identify one shared gate and one shared up projection per layer across 40 layers. They account for 80 of the 100 packed Q8_0 matrices at this shape. Matrix counts are not launch counts: a production experiment must first show the same activation allocation, compatible stream dependencies and distinct writable outputs in the actual graph. Shape alone is not authorization to pair nodes.

Compile [the paired grid](../../../research/qwen4/deep256_paired_q8.cu) and both control call sites in the same object. The control is the [public 87](public-87.md) 256-thread research kernel, **not** the installed stock graph. Use planar Q8_0 K=2,048, N=512, T=6 with one common Q8_1 input and disjoint output planes. The control submits two 64-block grids. The new grid maps blocks 0–63 to gate and 64–127 to up. Each block still stages the input independently.

| Two projections | Control | Paired |
| --- | --- | --- |
| Launches | 2 | 1 |
| Grid blocks | 128 | 128 |
| Threads / block | 256 | 256 |
| Weight bytes | 2,228,224 | 2,228,224 |
| Output bytes | 24,576 | 24,576 |
| Distinct input bytes | 13,056 | 13,056 |
| Staged input bytes across blocks | 1,671,168 | 1,671,168 |
| Unique addressed bytes | 2,265,856 | 2,265,856 |
| Global scratch bytes | 0 | 0 |

The 13,824-byte activation allocation includes an unused two-byte field per record. The staging count is an address calculation, not measured DRAM traffic. A single 64-block grid cannot independently occupy all 82 SMs on this 3090. The paired grid has enough blocks to do so, but might lose overlap between separate streams; the static evidence cannot resolve this.

## What the compiler emitted

Use the installed SM86 recipe in an isolated build with device visibility disabled. Extract the single SM86 image and inspect both symbols with the CUDA tools. Re-audit the sealed artifacts against the build hash without recompiling. Both audits returned identical aggregates.

| Per compiled kernel | Control | Paired |
| --- | --- | --- |
| Instruction sites | 256 | 240 |
| Signed DP4A sites | 24 | 24 |
| Four-word dot chains | 6 | 6 |
| XOR shuffles | 30 | 30 |
| Async load sites | 12 | 12 |
| Async commits | 3 | 3 |
| Store sites | 6 | 6 |
| Registers / thread | 40 | 40 |
| Dynamic shared B / block | 13,824 | 13,824 |
| Static shared B / block | 0 | 0 |
| Local B / thread | 0 | 0 |
| Stack B / thread | 0 | 0 |
| Spill load B | 0 | 0 |
| Spill store B | 0 | 0 |
| Maximum blocks / SM | 6 | 6 |

Both symbols meet the signed dot-chain, ordered scale / FMA, five XOR reductions per token and asynchronous staging checks. Sites are static instruction locations, not executed instruction counts. The block ceiling accounts for rounded register and shared allocations and thread limits, not achieved occupancy.

## What remains unproved

The host oracle assigned exactly one writer to all 3,072 outputs on each plane. Bit comparisons passed on 11 boundary / seeded rows per projection, 132 outputs total, with signed extremes and dyadic scales. Overlap, misalignment and address wrap were rejected in the host model. No CUDA kernel was launched. Before adoption, measure device output and guard parity, actual pairing eligibility, and paired graph latency versus the same two independent calls. The [public 89](public-89.md) verifier result is a reason not to infer application speed from a kernel screen.

## Reproduction

Use [`deep256_paired_q8.capture(source)`](../../../research/qwen4/deep256_paired_q8.py) in a new private issue-109 directory with the pinned compiler recipe. Then run `study(source, expected_sha256=build_sha256)` against the sealed evidence. The aggregate uses sorted two-space JSON with a final newline. The focused local checks passed (6 tests); portable CI also passed on the measured revision.

- Build SHA-256: `af1e4a5e079b7ea8c135fa41686aba4f5196df237d95f88160a040f5a5b878ab`
- Image SHA-256: `373f907d002cd150e3d961c4e49161f8b2503e9ed6f0e4b49c9f0fb8584a6eb2`
- Object SHA-256: `ece6f3363ddee99e90047dccf9cef1a7df55dad08d76bc2b51531b265537bd9d`
- Paired source SHA-256: `834d9ee1258ad74f5c52c7659a980a604c863681cd2df6bbad4c465ae31a0ec0`
- Stock source SHA-256: `600b4743dc074338d0b8f28b1fb6d54917c48cc528dc15cc1faf045874e2310d`
- Control instruction digest: `9b35fd68d20d6e84407acece745bcc7cd24ae75528fcf35e48b36a0d77e21a4f`
- Paired instruction digest: `4cb842e115462935b8cd689f17fbd1c22963efe1a12abb98bb2fe648018a661e`
- Aggregate SHA-256: `c2e567e6de38f6bb7a510d13857e084a354187f3865cd0bf42ee6f52bcea9f14`
