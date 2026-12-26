# Public epoch 7 · One-deep CPU verification

## First live comparison

[Reviewed remainder](https://github.com/arathi-research/infer-engine/pull/21). Compare serial / one pending check / serial on three fresh 256K workers, an identical 22-task order and six drained blocks. No retry. Keep the 325 s planning bound, 330 s work limit and 180 s recovery reserve. Require verified repairs/hour at least 5% above both controls and their drift, paired lower bound above one, identical outputs and verdicts, real overlap only on B and no hidden request regression.

Before admission, require the retained supervisor record proving the historical stop followed a successful device exit. Link each intervening stock generation through the previous reservation and verified handback. Neither validation changes the measured work, past receipts or budget.

**Retain serial grading.** [Frozen source](https://github.com/arathi-research/infer-engine/commit/687bf8298df0dd69b526e800af67be8f1dfece48) · [reservation](https://github.com/arathi-research/infer-engine/issues/7#issuecomment-8103127810) · [handback](https://github.com/arathi-research/infer-engine/issues/7#issuecomment-8103202037). B overlapped 1.807 s of grading with generation. Its panel took 3.52% less wall time than A1 and 5.58% less than A2, but `picker-availability` failed both checks on B and passed both on A1 and A2. B gained no solves. The two controls matched solve sets but differed on six answer hashes and one failure code. This is not a causal estimate of overlap on model quality.

| Arm | Original /16 | Transfer /6 | Holdouts /4 | Panel s | Verified/h | Native prefill / decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| A1 serial | 10 | 3 | 2 | 21.302 | 2197 | 2221 / 411 |
| B overlap | 9 | 3 | 1 | 20.553 | 2102 | 2216 / 398 |
| A2 serial | 10 | 3 | 2 | 21.768 | 2150 | 2199 / 404 |

These rates extrapolate short panels, charging the exact tool once. B / faster serial **0.957×**, control drift 1.022×; paired 95% interval **0.854–1.068×** from 10,000 seeded resamples of the six whole blocks, reselecting the faster control. Zero measured overlap on both controls. Each arm used 9,329 writer input tokens, zero reuse or reasoning, and generated 5,696 / 5,806 / 5,810 writer tokens. The tool signatures matched. All three solved `recursive-schema`, `writer-overlap`, `bracket-metric`, `cache-report`, `system-prefix`, `behavioral-gate`, `tool-contracts`, `slot-coverage`, `blocked-contrast`, `dispatch_lots`, `quote_packs` and `split_credit`. Mismatch / format / definition / exception counts were 7/1/1/0, 7/1/1/1 and 6/2/1/0. No retries.

| Seconds, median / p95 | Queue | First and visible token | Reply | Verdict |
|---|---:|---:|---:|---:|
| A1 | 1.078 / 3.088 | 1.270 / 3.316 | 1.778 / 4.021 | 1.901 / 4.137 |
| B | 0.966 / 3.114 | 1.158 / 3.300 | 1.713 / 3.888 | 2.697 / 5.299 |
| A2 | 1.102 / 3.179 | 1.298 / 3.408 | 1.808 / 4.124 | 1.923 / 4.258 |

Times include queueing from block release. Median first-token service time excluding queueing was 204 / 205 / 205 ms. Startup was 11.68 / 13.47 / 13.63 s. Worker samples averaged 8.27 / 8.28 / 7.79 CPU cores, with peak cgroup memory 26,869 MiB; minimum free VRAM 1,957 MiB and available RAM 41,617 MiB. All 181 host samples were free of paging, no worker swap or OOM. Minimum remaining work time recorded through final arm release: 179.71 s. Verified each drain, stock 256K generation and router. Charged 180.42 s including recovery, 450.10 s cumulative. No deployment.

Independent replay matched all three panels and the sealed decision `f724352c63f143f4f5a430e11f64be0999b225927c66b8532ebdbbec8c8fa368`. Passed 288 portable and 370 host tests, two five-case root checks and offline profiler verification. Historical pre-receipt CUDA exit and both prior stock handbacks were matched to the reviewed record before admission.

## Original offline screen

**Blocked, offline evidence only.** [Issue #7](https://github.com/arathi-research/infer-engine/issues/7) · [reviewed source](https://github.com/arathi-research/infer-engine/commit/69292d6d91b8726c453caac63edd135d70da222d). The [device safety stop](public-4.md) prevents another live reservation. The original ledger was not reset. No model invocation, interruption or deployment in this epoch.

An identical 22-writer order and the same frozen prompt manifest as #5 bind the three views. The 16 originals and six transfers require 26 verdicts including four independent checks. There are five four-writer blocks and one two-writer block. Each block drains before the next release, and the final tool is paid once per draw. No retries, second inference request or policy changes.

Only B may overlap a checker with the next independent generation. The owner sends, joins and records; one checker thread grades in order. Charge 60 s per outstanding or newly admitted check, including holdouts. The maximum within-block pair is three checks plus a 25 s writer envelope. The 325 s planning bound includes handoff, three starts, panel work, drains and the final checker reserve. Live headroom is checked again before each send, while streaming, at admission and through the last join.

Any future speed claim needs nonzero measured intersections on B, zero on both controls, identical answers, draft counts and verdicts, a verified-rate win above drift with paired six-block uncertainty, and no hidden writer slowdown. This is a pipeline experiment, not a change to expert execution.

## Verification

250 portable tests passed. Exercised checker failure during streaming, cancellation while grading, insufficient reserve for pending plus new checks, ordered joins, duplicate intervals, exact tool cost and queue savings masking slower writers. Schedule tests use controlled timing, not measured inference throughput. Private offline receipt SHA-256: `1a3f27f1a56b01579001b70cc4e9e9cfe1a568e5ad22d50d321fe619b816f542`. There are zero measured model arms. Latencies, verified tasks per hour, solve deltas, confidence intervals and live resource minima are unavailable. Do not rank this as a model result.
