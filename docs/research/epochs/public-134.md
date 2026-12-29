# Public 134 · Native full-backing source integrity

[Issue #134](https://github.com/arathi-research/infer-engine/issues/134) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8189407153) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/d9983c3ff405cde23f62840a7ae87480efb9f3ec) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52551170815)

**Retain.** All 120 tensor extents matched the native pack. Scattering the first, last and one seeded interior expert in every layer reproduced 195 MiB byte for byte. This clears input integrity, not the running loader.

## What was checked

Authenticate the original [public 113](public-113.md) plan, bounded-warning diagnostic and unchanged input stamps. Parse the GGUF metadata using the pinned reader in an isolated Python process. Independently validate the v3 packing table against all 40 layers × three expert roles. Gate and up must have storage type 23, shape 2,048 × 512 × 256; down must have type 12, shape 512 × 2,048 × 256. Require exact type-dependent lengths and absolute offsets, 32-byte alignment, non-overlap, file bounds, 256 experts per layer and contiguous arena offsets. Each expert occupies 1,703,936 bytes.

## Sampled payload

The GGUF header spans 11,012,736 bytes. For each layer draw IDs 0 and 255 and one interior ID with seed 173. Assemble a single gate/up/down blob using pack offsets, then compare it in 64 KiB chunks against original GGUF slices computed from the independently parsed tensor start and pitch. All 204,472,320 bytes matched. This checks 120 sample experts of 10,240, not a byte scan of every expert or a readback from a live process. The full-file SHA below is the original authenticated input pin, not a new whole-file hash.

**Decision:** combine this pass with the [capacity screen](public-129.md) before considering the native arena. Require live confirmation of registration, payload, capacity, dispatch and output parity. Nothing was written to the source files; no packed copy was created. No live workload, reservation, API generation or deployment. This comparison cannot determine throughput, latency, output quality or the safety of a future run.

## Reproduction

Run [`deep256_arena_integrity.study`](../../../research/qwen4/deep256_arena_integrity.py) on the sealed public 113 directory with the original immutable model, layout and GGUF reader available. The focused local checks passed (19 tests); portable CI also passed on the measured revision.

- Original GGUF SHA-256: `2d1d1cd54a2020ada6740f8b629ab2a82348f710751d67750ba477958e6fe7f7`
- Header SHA-256: `e327f24786bbdf29b5170cf8172ea687b7b480aff7b9f215530e8272043d0775`
- Source handback SHA-256: `dff50496e5a39a90648daa2f6b06ea26c26af8a7f81c3d28f95b50f3b45c6244`
- Aggregate SHA-256: `6d14f9b54949c438796a477729bda2893fc00a9ed02907a1e9a4b26b5d34927e`
