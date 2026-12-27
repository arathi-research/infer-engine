# Public 61 · Two-block AVX-VNNI down projection

[Issue #61](https://github.com/arathi-research/infer-engine/issues/61) · **Retain stock.** The K=512 specialization passed the rotating P-core primary against both controls. On a warm P-core matrix it took 4.21% longer than the generic word dot, exceeding the 3% secondary limit. No general dispatch change.

## What ran

The [new specialization](../../../research/qwen4/deep256_single_overlay.py) interleaves the two 256-input blocks using four integer chains, keeping both ordered floating-point chains, the minimum correction and the reduction. One linked binary contains the unchanged AVX2 implementation, the generic one-row AVX-VNNI arithmetic from [public 51](public-51.md), and the K512 candidate. It uses no earlier timings. The installed quant object and engine link reproduced exactly. Disassembly found 0, 8 and 16 VEX YMM `vpdpwssd` sites respectively, with no EVEX in those paths. The original x4 policy was not changed.

The [native probe](../../../research/qwen4/deep256_single.cpp) used 96 real layer-zero Q4_K down matrices from Qwen4 35B-A3B IQ4_XS, a seeded Q8_K activation and a separate scalar oracle. All three arms matched the oracle bitwise on **196,608 real rows** on each core type. Each also passed 128 synthetic cases including unaligned inputs, both saturation extremes, nonuniform minima, signed zero, output guards and widths 256, 512, 768 and 1024. The selected targets, forced AVX2 and disabled VNNI fallbacks were checked before timing.

## Results

Intel Core i7-14700, one CPUID-verified P-core and one E-core, separately. A warm pass revisits one 576 KiB matrix 96 times; a rotating pass sweeps 54 MiB versus 33 MiB LLC. Values are median **ns per row**, using the faster of the two flank medians for each control.

| Case | Stock AVX2 | Generic VNNI | K512 VNNI | K512 time vs stock | K512 time vs generic |
|---|---:|---:|---:|---:|---:|
| P rotating (primary) | 15.934 | 15.640 | 13.127 | −17.62% | −16.07% |
| P warm | 11.248 | 10.739 | 11.191 | −0.51% | +4.21% |
| E rotating | 33.754 | 34.379 | 31.900 | −5.49% | −7.21% |
| E warm | 28.546 | 29.369 | 29.247 | +2.46% | −0.42% |

Each case used 17 stock / generic / K512 / generic / stock brackets. On the primary, the paired 95% bootstrap intervals for control time divided by K512 time were **1.206–1.221** (stock) and **1.183–1.199** (generic). Both exceed one, both median time reductions exceed 5%, and flank drift was 0.59% and 0.54%. Resampling used complete brackets, 10,000 draws and seed 173. Independent recomputation matched the [sealed decision](../../../research/qwen4/deep256_single_study.py).

The data support a narrower hypothesis: distinguish sustained rotation from hot repeated rows **before** choosing the specialization. Matrix size alone cannot identify reuse. Neither case measures the 13-worker pool or tokens per second. The one-shot check kept the same serving generation and recorded no paging or throttle-counter change. See [procedure](../../../research/qwen4/README.md).

| Private evidence | SHA-256 |
|---|---|
| Sealed build | `34eab678ec87d45a42ad425f391e27381f67fb8c8ccbb0e86a24f6b7628a055c` |
| Complete instrument frames | `b0f902731f599228a700709622ac31c9a7dcb1eaf7e027bb99bbfbfee2255a16` |
| Replayed decision | `5ac801cd94f608afac676f0f65b969c729298d4a401ca71f24d5534e9723e641` |
