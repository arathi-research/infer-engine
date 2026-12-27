# Public 52 · Signed DP4A in the resident expert path

**Retain stock.** [Issue #52](https://github.com/arathi-research/infer-engine/issues/52) shortened the signed integer dependency chain on SM86. The full resident call took **78.652 µs vs 78.560 µs** for the faster stock control, 0.12% longer. The split path won one of twelve paired triplets. It is not a serving finalist. These are grouped CUDA event times, not application throughput.

## What ran

The installed SM86 default selects mode 8. The verifier uses equal group and entry caps with prequantized activations. This private sibling changes only raw IQ4_XS / Q4_K (23/12) at 2048 × 512 with no grid override. The [overlay](../../../research/qwen4/deep256_fused_ptx.patch) keeps both dispatches in one binary; the emitted graphs confirmed the stock and alternate fused gate/up symbols feeding the same LDS down kernel. Their grids were (16, cap) and (32, cap), 256 threads each, with 9,216 / 2,304 dynamic shared bytes respectively. An explicit grid and unequal caps both selected stock.

At K=2048 there are eight 256-element blocks, not the ten needed for the separate 80-segment subwarp path. Disassembly of the reachable full-warp region found 160 signed IDP.4A sites on both sides: 20 chains of eight became 40 chains of four plus 20 integer joins. Static instruction sites there rose from 1,477 to 1,500. Both fused kernels used 64 registers, 1,024 static shared bytes, zero stack/local bytes and no local loads/stores. Down used 64 registers and zero static shared bytes. The shorter chain alone did not improve this workload.

[Probe](../../../research/qwen4/deep256_fused_ptx.cpp) checks included 512 integer/subscale cases, opposite poisons, empty groups, repeated inputs, irregular scatter, the 4→5 split and untouched float scratch, padding and guards. Phase 1 matched all 576 hidden bytes per entry. Phase 0 matched the complete active outputs and timed images. The [#51 sample](public-51.md) contains 128 ordered dispatches, 3,534 resident groups and 5,367 entries. Its inferred cap histogram for 8 through 48 in steps of eight is 4 / 2 / 2 / 30 / 0 / 90. Shapes are trace-derived; activations, weights and slot identities are synthetic. Gate/up alone rotates 106,954,752 bytes across 96 slots against 6 MiB L2.

## Phase 0, µs per complete resident call

Each arm: 32 warmups, 128 timed calls per triplet. Twelve stock/split/stock triplets per row. Δ is split time relative to the faster control median (negative is better); the paired 95% interval is for faster control time / split time, 10,000 resamples, seed 173. Drift measures the slower control relative to the faster one. Wins require beating both flanks in the same triplet.

| Shape | Stock 1 | Split | Stock 2 | Δ time | Ratio interval | Drift | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mix | 78.584 | 78.652 | 78.560 | +0.12% | 0.9936–0.9996 | 0.03% | 1/12 |
| T1 | 18.343 | 18.051 | 18.088 | −0.21% | 0.9798–1.0068 | 1.41% | 7/12 |
| T2 | 18.988 | 19.297 | 18.996 | +1.63% | 0.9817–0.9868 | 0.04% | 0/12 |
| T3 | 24.700 | 24.948 | 24.704 | +1.00% | 0.9872–0.9909 | 0.02% | 0/12 |
| T4 | 28.184 | 28.632 | 28.168 | +1.65% | 0.9834–0.9839 | 0.06% | 0/12 |
| T5 | 39.588 | 39.916 | 39.581 | +0.85% | 0.9912–0.9921 | 0.02% | 0/12 |
| T6 | 42.539 | 43.196 | 42.532 | +1.56% | 0.9843–0.9854 | 0.02% | 0/12 |
| T7 | 45.572 | 46.304 | 45.556 | +1.64% | 0.9836–0.9840 | 0.04% | 0/12 |
| T8 | 48.796 | 49.616 | 48.792 | +1.69% | 0.9831–0.9836 | 0.01% | 0/12 |

No secondary regression exceeded 3%, but the mix missed the required 5% reduction, lower ratio bound above one and gain beyond drift. No end-to-end rerun or deployment.

## Recovery and replay

One no-listener window, 55.224 s of 420 s including recovery. 1,840.073 s cumulative, 3,559.927 s left. Both ten-sample drains passed, no host paging or OOM. A fresh stock Qwen4 256K invocation, original alias, picker, router, coordinator, monitors and sealed installation were verified. The [offline replay](../../../research/qwen4/deep256_campaign_matrix.py) reconstructed the decision; eight plan and nine handback mutations were rejected. Draft [checks](https://github.com/arathi-research/infer-engine/actions/runs/52054006071) passed at `ce3beb51567ef32dc52f37973573901f2756a4f4`.

| SHA-256 | Value |
|---|---|
| Probe | `d6f22964600999d5cd25ced4dd02cb9eb767361e00dd4a151142915ac1da9194` |
| Build | `349b0e8759d697610ff36bc39066686bdfcf220dbfdad3b3d981bc452707caf4` |
| Plan | `a5b4ad0db0bdef76bc1f4a48f721725e97fc218e7129f3ab2d086c573315e7f4` |
| Payload | `8df6949365c3d2a29adf6da0a5e93edaedb57f746285a9884edaf4e4f2695508` |
| Journal | `cf4f6d04e937cb31e4efc6086f84a4b1001138c4d45307e5bb9f8cbc2e74e433` |
| Evidence | `207ef4fa73e2f037b82bf7bb7d5a3ffa4e166fe74fb119f8d5e16818b3e2d686` |
