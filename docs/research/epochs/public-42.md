# Public 42 · Matched native expert arithmetic

[Protocol #42](https://github.com/arathi-research/infer-engine/issues/42) · [Position evidence](public-41.md) · [Route capture](public-37.md)

## Design

Localize the earliest observable numerical boundary without a sampler,
draft model, KV cache, network listener or timing loop. Use the first
extra minimum-one expert in each five-layer band of the original short
prompt, not the experts with the largest differences. Check the original
route digest and all 120 split gate/up/down tensor ranges against the GGUF.
Use the installed IQ4_XS gate/up and Q4_K down implementations (types
23/12, 2,048 input and 512 intermediate channels), native dispatch defaults
and unmodified CPU and SM86 archives.

Each cell uses the same finite FP32 input prefix on both sides, widths 1,
2, 4 and 6. Six deterministic activation rows are reused across eight
experts and widths, not 104 independent examples. Run CPU, GPU, GPU, CPU;
check unmodified padding and nonzero finite active rows. Compare the
reconstructed quantized inputs, reconstructed quantized SwiGLU results
and final FP32 down projections. The first two comparisons use scale ×
integer components, not byte comparisons of incompatible formats. Relative
L1 is the sum of absolute differences divided by the sum of absolute CPU
values, accumulated over all active components. Any repeat mismatch blocks
interpretation. This cannot establish which processor is more accurate,
identify the original hidden state or attribute a generation to a kernel.

## Result · placement is not bit-preserving

All 32 cells passed the within-processor repeats. No mismatches there.
Across processors the **first measured difference is already in activation
quantization**. CPU uses Q8_K (256-component blocks); CUDA uses Q8_1
(32-component blocks). A change in the input approximation precedes the
expert dot products. The final difference includes all later stages, not
just the input rounding.

| Stage | Components | Unequal values | Unequal FP32 bit patterns | Relative L1 | Max absolute |
|---|---:|---:|---:|---:|---:|
| Reconstructed input | 212,992 | 212,120 | 212,576 | 0.430281% | 0.00784242 |
| Reconstructed hidden | 53,248 | 50,288 | 51,651 | 2.483896% | 0.03628325 |
| Final projection | 212,992 | 212,992 | 212,992 | 1.794425% | 0.02136387 |

Signed zeros can differ in bits without differing numerically. Absolute
magnitudes at different stages have different scales. No tested width
eliminated the difference.

| Rows for the expert | Final relative L1 | Different cells / total |
|---:|---:|---:|
| 1 | 1.809206% | 8 / 8 |
| 2 | 1.772155% | 8 / 8 |
| 4 | 1.797909% | 8 / 8 |
| 6 | 1.797069% | 8 / 8 |

Keep the serving path unchanged. These values are **not** task error
rates or proof of a defective implementation. The sample makes it unsafe
to assume a cache or scheduling change preserves outputs. Test any new
ranking on short controls and held-out jobs before a throughput claim.

## Reproduction and safety

[Measurement source](https://github.com/arathi-research/infer-engine/commit/476645b286dfe19ad082ee9cb14dc430b39cfa1e) ·
[Admission](https://github.com/arathi-research/infer-engine/issues/42#issuecomment-8108892065) ·
[Release](https://github.com/arathi-research/infer-engine/issues/42#issuecomment-8108927633) ·
[Build and replay](../../../research/qwen4/README.md)

The device-hidden control matched 32 CPU repeats. Checked the offsets
independently, reproduced the installed engine link and required the native
CPU and GPU archives. The probe checked the four kernel names and grids
using non-executed CUDA graphs for all widths. One transient unit completed
the pre-CUDA, context-live and payload-complete acknowledgements. No
listener, worker swap, OOM or host paging. Minimum recorded free VRAM
23,847 MiB; available host memory 56.76 GiB. Both ten-sample drains passed.
Fresh 256K serving and router restored. Charge including recovery: 53.007 s;
cumulative 1,696.793 s. No speed measurement or deployment.

| Binding | SHA-256 |
|---|---|
| Program | `3a91c9c4e63a3acc854fa9d81244eba2b34cdc5bb7859921be195e05466ffed1` |
| Build | `19e7b47b469845a76efd3e2782ee0b2b8e081d115a1af95ba5db4415a27140b5` |
| Plan | `088bed95ba45a465b6719b6bc67bc0291107b1b1914be3bb11efca4aba5a2226` |
| Evidence | `81b45f42ab194d29e08edee0e85eedf88f39a2067e779c6b062f90c6fbb54da1` |
| Journal | `d0c28bfe7f0efab69f743196fe50d0f97ca3035b4ac988788376a806df1ab827` |
| Cells | `01334e1d7392e5fbd50b981a20373db111b117cdd5010372cf0c8234ffd57248` |
| Replay | `1d89fd9855a70cd00c4b596c2bbc5b091b8b14cfaf20db262d6e5f685f61631c` |
| Private proof | `9445e56796711a17135095950f0e738ec12a6dcb5742529586439f8872c00092` |
