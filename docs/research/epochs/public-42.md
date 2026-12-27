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
