# Public 206 · Paired shared-memory loads for Q8 projection

[Issue #206](https://github.com/arathi-research/infer-engine/issues/206) · [PR #208](https://github.com/arathi-research/infer-engine/pull/208) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/a846fd427d85f1509ef385d4bf9e2d0e4b07b721) · [Draft CI](https://github.com/arathi-research/infer-engine/actions/runs/52664339839) · [Source](https://github.com/arathi-research/infer-engine/blob/a846fd427d85f1509ef385d4bf9e2d0e4b07b721/research/qwen4/native_ptx_probe.cu) · [Host oracle](https://github.com/arathi-research/infer-engine/blob/a846fd427d85f1509ef385d4bf9e2d0e4b07b721/research/qwen4/native_ptx_oracle.hpp) · [Tests](https://github.com/arathi-research/infer-engine/blob/a846fd427d85f1509ef385d4bf9e2d0e4b07b721/research/qwen4/test_native_ptx.py)

**Retain as a lead only; stock is unchanged.** Paired shared-memory loads compile to fewer static load instructions without changing the theoretical occupancy ceiling. This is not a device correctness or performance result.

## Comparison and host checks

The control is `deep256_q8_cta256`, the [public 87](public-87.md) research kernel, not the installed stock graph. The candidate `native_ptx_q8_cta256` pairs shared-memory float loads with `ld.shared.v2.f32`. Both CPU tests passed, including 384 distinct scales and opposite-sign half-block markers. A GNU C++20 scalar oracle was bit exact for T=6, K=2048 at N=512 and N=8192: respectively 3,072 and 49,152 output cells for each of the two poison patterns, `0x5a` and `0xa5`. These host checks do not establish device execution parity.

## Compiled SM86 evidence

CUDA 12.8.93 compiled only the two named entries as C++17 with `-O3`, `sm_86` and `--cubin`. The `nvdisasm -c -ndf` comparison is static instruction-site evidence, not executed instruction counts or traffic measurements.

| Per kernel | Research control | Candidate |
| --- | ---: | ---: |
| Shared loads in K-pass loop | 6 scalar LDS | 3 LDS.64 |
| Shared store static sites | 2 scalar STS | 1 STS.64 |
| LDS.128 sites | 6 | 6 |
| Signed IDP.4A.S8.S8 sites | 24 | 24 |
| FMUL / FFMA sites | 6 / 6 | 6 / 6 |
| SHFL.BFLY / FADD sites | 30 / 30 | 30 / 30 |
| Output stores | 6 | 6 |
| LDGSTS.E / LDGDEPBAR | 12 / 3 | 12 / 3 |
| Registers per thread | 40 | 40 |
| Dynamic / static shared bytes per CTA | 13,824 / 0 | 13,824 / 0 |
| Threads per CTA | 256 | 256 |
| Theoretical CTA ceiling per SM | 6 | 6 |

Both retain six independent four-operation signed dot chains, one wait and a block barrier. Neither has calls, spills, local memory or stack allocation. The three paired PTX loads became three LDS.64 instructions rather than six scalar LDS instructions; this reduces instruction sites, **not bytes**. Other scheduling and address instructions changed, and one weight-scale `LDG.E.U16` became `LDG.E.U16.CONSTANT`.

- Cubin SHA-256: `309a0f224e412105ae1588d9e63242ddb0cadec298f0a412456bd5d48c734049`
- `nvdisasm -c -ndf` output SHA-256: `a9aa421898facec1190f1716348838b958fd185fefcfe1df6cb52c0f7bb0355c`

## Next decision

No device launch, device correctness check, profiler run or timing was performed. The next decision requires an isolated device comparison against the same research control: verify exact outputs and guards for both widths and adversarial inputs, then measure the complete relevant path under a valid paired bracket. Fewer static instructions alone cannot establish a speedup, and even a kernel win would not qualify the serving graph. Keep the existing serving default until separate end-to-end qualification.
