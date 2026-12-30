# Public 207 · Grouped AVX-VNNI scale handling

[Issue #207](https://github.com/arathi-research/infer-engine/issues/207) · [PR #209](https://github.com/arathi-research/infer-engine/pull/209) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/d736803dd229dbe87e04d0a8f1dc2121c31f9ddd) · [Draft CI](https://github.com/arathi-research/infer-engine/actions/runs/52664367042) · [Result evidence](https://github.com/arathi-research/infer-engine/issues/207#issuecomment-8207528705)

**Decision: retain the existing path.** The candidate did not meet the primary saving or secondary regression gates. These are isolated row-call measurements, not an engine or serving speed claim.

## Correctness and code generation

The probe was compiled with GCC 15.2, C++20 and `-O3`, without fast math and with `-ffp-contract=off`. Two tests passed: scalar and guarded SIMD. They checked full outputs and parity guards; refusal of multi-CPU affinity also passed.

Per-symbol `objdump` inspection found no calls, EVEX instructions or saturating instructions, and confirmed VEX `vpdpwssd`. The candidate has two `vpsrlvd` and eight `vpermd` static sites, with no `vpbroadcastw`, versus two stock T4 and eight stock T2 `vpbroadcastw` sites. Static `movzx` sites fell from 4 to 2 for T4 and 10 to 2 for T2; vector stack-pointer references rose from 4 to 11 and 0 to 4 respectively. These are static counts, not dynamic costs: in particular, stock T4 loops while the code has different unrolling.

## Timing

On an Intel Core i7-14700, P-core and E-core runs were independently pinned. After untimed warm sweeps, each width used 17 A/B/A triplets. Each timed measurement contained 16 × 256 grouped K2048 row calls, arranged as 4 × 64; each row call produced T outputs. A is the existing path and B the candidate. The ratio is the faster flank median divided by the candidate median, so greater than one favors the candidate. Intervals are paired 95% bootstrap intervals using 10,000 resamples and seed 173; wins count candidate wins in 17 triplets.

| Core and width | A1 median (ns) | B median (ns) | A2 median (ns) | Faster-flank ratio | 95% interval | Wins |
|---|---:|---:|---:|---:|---:|---:|
| P T4 | 513,845 | 490,858 | 485,643 | 0.989376 | [0.984223, 1.000053] | 5/17 |
| P T2 | 351,322 | 332,972 | 319,311 | 0.958973 | [0.957761, 0.965605] | 0/17 |
| E T4 | 1,603,688 | 1,600,693 | 1,603,797 | 1.001871 | [1.000348, 1.002515] | 11/17 |
| E T2 | 833,049 | 969,211 | 833,132 | 0.859513 | [0.857673, 0.860451] | 0/17 |

Against the faster flank, T4 was 1.07% slower on P and 0.187% faster on E; T2 was 4.28% and 16.35% slower respectively. A qualifying result required at least 5% primary saving beyond flank drift, a bootstrap lower ratio above 1 and no more than 3% T2 regression. Neither core qualifies, including the small E-core T4 gain.

During sampling, package temperature was 39–43 °C; throttle, swap and OOM counters did not change. The host was idle and the owner unchanged. No GPU was used and no service was modified.

| Private evidence | SHA-256 |
|---|---|
| Probe | `ba113c151f900ea3eb54ac547064dc27a4efbfdeffa1d6f18c6e1e6a41240d01` |
| Decision | `22a8ccfd914591cfa4a70eda7f67c3a97d9836ddc5468b07e04e3cadada9d901` |
