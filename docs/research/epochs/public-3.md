# Public epoch 3 · IQ4_XS grouped CPU prefetch

**Retain the default 2,048-byte lookahead.** Disabling it increased mixed pooled time by 3.74% against the faster control and won 0/17 triplets. This is native CPU evidence, not a coding or serving throughput claim. [Issue #3](https://github.com/arathi-research/infer-engine/issues/3) · [measured source](https://github.com/arathi-research/infer-engine/commit/4799b3aa9a14c2c8c1153514ff9e17e693f3dd6e).

## Design

The i7-14700 ran 13 pinned pool workers plus the host, identical placement throughout. The installed CPU and quant archives linked the probe; the installed program relink and rebuilt IQ object matched byte for byte. All 40 native layout rows matched the pinned 23/12, 2048×512 layout. Each child read the separate gate, up and down tensor ranges of 96 experts into a 156 MiB working set (33 MiB LLC). Activations were seeded synthetic data, not a replay of production routing. T1 kept the singleton path; the multi-token threshold stayed at two.

Fresh processes: default → `STRATA_IQ_PREFETCH=0` → default. Both AVX2 and AVX-VNNI passed T1–8 byte parity, partial rows and guard checks. Only native AVX-VNNI was timed. Each of 17 triplets used 12 jobs per call, 32 warmups and 128 measured calls per class. The primary mix contains four jobs each at T2, T3 and T4. Times cover the whole pool, not just the gate/up phase.

| Median µs/call | Default A1 | Off | Default A2 |
|---|---:|---:|---:|
| Mixed, rotating | 399.92 | 413.69 | 398.77 |
| T1 | 330.95 | 333.26 | 332.33 |
| T2 | 371.79 | 385.17 | 370.36 |
| T3 | 423.26 | 421.47 | 420.62 |
| T4 | 544.30 | 550.31 | 542.46 |
| T5 | 645.94 | 643.41 | 640.35 |
| T6 | 711.96 | 709.84 | 712.69 |
| T7 | 863.56 | 868.85 | 869.76 |
| T8 | 972.19 | 974.82 | 978.08 |
| Mixed, warm | 400.36 | 405.21 | 401.22 |

Faster-control time divided by candidate time: **0.9639×**, paired 95% bootstrap interval **0.9515–0.9722** (10,000 resamples, seed 173). Flank drift 1.0029×. The ≥5% time reduction failed; T2 also exceeded the 3% regression limit. No serving bracket, composition or confirmation.

## Attribution and safety

The matched bandwidth probe measured 44.54 GB/s host read+write, 19.39/18.82 GB/s H2D/D2H, 840.21 GB/s device read+write and 69.76 TFLOP/s BF16. The 545,259,520 active expert bytes per model token are not all CPU work. Earlier matched coding controls reported 99.45–99.49% decode cache hits. At 99.45% hits the simple 512-token model gives about 3.70 ms device and 0.067 ms host floors, not measured stage shares. Neither the actual CPU multi-row fraction nor its end-to-end ceiling is known. Cache misses do not establish group widths.

One busy admission was deferred before validation. The completed CPU run took 57.65 s; service interruption 0 s. The same stock 256K generation passed admission and return checks. GPU resource minima and solve deltas are not applicable. Portable tests: 213 passed; targeted host/AVX tests: 16 passed. Both sandbox control suites and the frozen pack checks ran before timing. The 54 process receipts were rescored independently.

Private evidence SHA-256: `bc20d56b34555a8f8d2d522f60264b8448f53f0d05c2f8111c39a5cd1bdf2d37` (process records); `015be3425755aa43328491dc4f0b73f36ddd335bc1d2db8fafc32ef63d6f7cc9` (decision). No deployment.
