# Public 110 · The IQ4_XS signed-byte compatibility edge

[Issue #110](https://github.com/arathi-research/infer-engine/issues/110) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8170900572) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/fc13ad3729eee6c21eb9ddf68ca14331dc616023) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52434177865)

**Retain.** Both arithmetic paths matched the scalar reference on all 6,088 regular groups. On deliberately injected −128 activations, widened AVX-VNNI remained scalar-exact but differed from AVX2 sign folding on 2,016 of 2,048 groups. Do not dispatch it as a drop-in replacement.

## Executed on the host CPU

Compile a separate [C++ probe](../../../research/qwen4/deep256_signed_vnni.cpp) in the private CPU build sandbox. Bind the native source, reproduce its sign-folding integer group and compare it with an independent signed scalar calculation and a widened 16-bit VNNI path. This is **not** a call to the installed expert kernel. Both ISA checks passed and symbol-specific disassembly confirmed VEX-encoded `VPDPWSSD` on YMM registers, not an AVX-512 path.

Use seed 173, the IQ4_XS table, 32-byte groups, signed scales from −32 to 31, guarded input pages, varying alignment and output canaries. Exercise one through eight groups per block, regular activations from −127 to 127, then forced −128 under negative weights. Compare all eight integer lanes per group and a separate ordered tree reduction per block. No guard failures.

| Compared with signed scalar | Sign-fold AVX2 | Widened AVX-VNNI |
| --- | --- | --- |
| Mismatching groups, standard range | 0 | 0 |
| Mismatching groups, −128 diagnostic | 2016 | 0 |
| Mismatching block reductions | 256 | 0 |

Regular: 768 blocks. Extremes: 256 blocks. The latter have 32 zero-scale groups, accounting for the 32 matching diagnostic groups. Every AVX2 lane matched the explicitly wrapped sign-folding calculation; no disagreement was unexplained.

## Why it fails the compatibility screen

This is not saturation in the pairwise add. The largest two-product magnitude is bounded by 32,512, below 32,767. The eight-group scaled lane bound is 16,646,144. The difference arises **before** addition.

The pinned native `src/quant/x86/dot_avx2.cpp` documents the byte wrap as part of the output contract at lines 17–19 and uses sign folding for IQ4_XS at 206–220. Negating the most negative signed byte in a byte lane yields −128 again, not +128. Widening before multiplication can be faithful to ordinary signed arithmetic and still be **wrong for a bit-compatible replacement**. A follow-up should preserve that wrap explicitly, or prove that the real producer excludes the case for every dispatch path. Do not silently clamp activations.

The installed `src/quant/x86/q8k_avx2.inc` uses `-127.f / mx` for the regular Q8_K path. The probe injects −128 deliberately; it does not demonstrate that value occurring in normal model traffic. The source also handles degenerate scales. Reading one producer does not establish a universal range contract. [Public 3](public-3.md) already used native AVX-VNNI on grouped CPU work: this probe asks a different question about changing the byte-product arithmetic, not about enabling a missing instruction set.

The full block-scale FMA chain, activation production, native dispatch and pool performance remain outside this probe. There are no timings, CPU speedup claims or changes to the service.

## Reproduction

Use [`deep256_signed_vnni.study(source)`](../../../research/qwen4/deep256_signed_vnni.py) once in a new private issue-110 directory with the pinned compiler recipe. The aggregate uses sorted two-space JSON with a final newline. The focused local checks passed (5 tests); portable CI also passed on the measured revision.

- Build SHA-256: `f802cfe3cd5462d57d35537f0d0bc4e9ee91e2da86a50b41bf9abdd30f481a52`
- Native source SHA-256: `770220492a2476af0c8cdd8e738f55c83dc9c30b18b0506278f13553c406f30b`
- Probe output SHA-256: `04504a64030fa8648398466805423f027fb8561079c5d9088581cace87b7487a`
- Probe source SHA-256: `010ff3e0abe47a920db6a60ea9baa2b7d500b716ee10f20b877e1f449d6b8020`
- AVX2 activation source SHA-256 (inspection only): `fed51434a85e27e3409a8ef2df33d3baa66dab0134221c3d2e28d3190c9e316f`
- Aggregate SHA-256: `8b17f09d7de8aba5097ff8ed39ad47bc31752a086907f639e1e68c65fd9c8d1b`
