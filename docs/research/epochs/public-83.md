# Public 83 · Traffic-isolated native expert pool

**Keep stock.** The [registered replication](https://github.com/arathi-research/infer-engine/issues/83) completed all 306 brackets on the i7-14700. Neither alternative cleared the 5% time reduction or beat stock's own drift on either captured trace. Neither is safe to apply across widths. This measures native pool calls, not token generation.

## What the controls show

The [paced comparison](../../../research/qwen4/deep256_isolated_pool.py) used the same executable, expert matrices and call plan as [public 79](public-79.md), but none of its samples. Each trace comprises 128 physical calls: 159 jobs in the early layers and 134 in the late layers, including the co-occurring wider jobs. Thirteen pinned workers plus the caller ran the original IQ4_XS gate/up computation. Only the singleton K512 Q4_K × Q8_K down path varied: stock (S), fixed AVX-VNNI (F), or worker-local recent ranges (R). Dispatch, placement and exact output checks passed.

Median µs per complete native call, 17 S/F/R/F/S brackets per row. F averages its two arms within each bracket. Savings refer to the **faster** stock median; negative values mean slower.

| Trace | S first | F | R | S last | F saved | R saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early | 52.778 | 38.076 | 38.257 | 38.502 | 1.11% | 0.64% |
| Late | 61.517 | 30.026 | 30.062 | 30.366 | 1.12% | 1.00% |

| Trace | Stock drift ratio | F speed ratio (95% interval) | R speed ratio (95% interval) |
| --- | ---: | ---: | ---: |
| Early | 1.371 | 1.011 (0.996–1.019) | 1.006 (1.002–1.015) |
| Late | 2.026 | 1.011 (0.998–1.018) | 1.010 (1.003–1.020) |

The intervals use 10,000 paired whole-bracket resamples (seed 173). R's intervals exclude 1, but that does not remove the order effect: comparing with the first stock arm alone would substantially overstate both improvements. The fixed path lost more than 3% on all 16 secondary controls. The recent path crossed that loss limit on warm widths 1–2 and rotating widths 1–3. With one warm token, stock's faster median was 17.024 µs versus 36.195 µs fixed and 41.208 µs recent.

Only **49 of 333,497** recent-hit rows (0.015%) came from earlier calls. The rest were adjacent ranges of the current call. All 160,699 early hits were within the call. Late hits comprised 172,749 within-call and 49 older rows. The warm width-one control detected 21,142 previous-call rows, while the rotating width-one control detected none. The heuristic can detect reuse, but these traces do not support using it to predict cross-call residency.

## Isolation and verification

The [isolation controller](../../../research/qwen4/deep256_isolation.py) held both exclusive leases, closed the public listener and paused both known backend collectors with a bounded fallback. The same Qwen4 256K invocation stayed resident. Each complete bracket was followed by at least 100 ms of cooldown; all 14 participants woke outside timing before each arm. The hottest admission was 56 °C (limit 60 °C), peak observation 62 °C (limit 80 °C). No paging or throttle counter changed. The single-use measurement through verified worker return took 56.38 s of 180 s. Both readers resumed after 57.40 s, their timer disarmed, and both authenticated APIs and all seven services passed checks. No trial unit or claim remained.

[Measured source](https://github.com/arathi-research/infer-engine/commit/774dea01c031a8e983706778f2bd8e032ea9cddf) · [CI](https://github.com/arathi-research/infer-engine/actions/runs/52373629472). The scoped checks passed (46 portable and 51 host/controller tests). Independent replay matched the complete decision byte for byte.

| Private evidence | SHA-256 |
| --- | --- |
| Build | `b614272ce9e0c3e9ea0adc77fb9816b431315aba0fd180b37352673251b79700` |
| Executable | `d3b7cac3143746647de25e246b4a75366daf45e21507c833d34cb9a68039d9f1` |
| Call plan | `2777c32e35eb0a2528bffa10994f8fea97dc2f2e1d9f55677a178d7a0bc780f8` |
| Native frames | `7c99b9b24c072c045e8879d5c09f0ae8b66973bec8cbabcffdb0ae1d0bde9585` |
| Thermal journal | `646f495ad7fcecbaf124e7fb0f439431febf3658ce81cf2ad508c5220e80365b` |
| Isolation receipts | `d1ba26a0435ca799b48573b6d03396526b12d71cada002c691349a72dedfe0d6` |
| Decision | `120c4abc2e5f2de82283b9044d1d1e4c1d28b53e6e510e21cc36401e85b5c47d` |
