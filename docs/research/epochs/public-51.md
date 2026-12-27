# Public 51 · CPU word dots and physical shapes

**Timing blocked.** [Issue #51](https://github.com/arathi-research/infer-engine/issues/51) passed all five parity and dispatch arms. A live API connection appeared between timed processes 44 and 45 of 51. The guard stopped without evicting the client. The connection's purpose is unknown. The comparison is incomplete: no admissible speed estimate, interval, CPU finalist or second attempt. No GPU reservation, stock interruption or deployment.

## Independent workload result

The complete census was reconstructed twice from the authenticated [host-planned capture](public-37.md), separately from the later device-planned admission replay. Each physical dispatch retained the ordered co-occurring row multiplicities, including the two halves of split-12 windows. Of 1,910,720 routed rows across 44,840 dispatches, 8,157 were CPU work, none were PCIe compute offloads. A CPU miss is not a time measurement.

| Physical work | Writers 1–16 | Writers 17–22 |
|---|---:|---:|
| Layer dispatches | 32,320 | 12,520 |
| CPU-active dispatches | 5,092 | 749 |
| CPU jobs at width 1 / 2 / 3 / 4 / 5 / 6 | 5,558 / 587 / 113 / 44 / 10 / 4 | 755 / 36 / 3 / 0 / 0 / 0 |
| CPU rows | 7,321 | 836 |
| GPU jobs at width 1 / 2 / 3 / 4 / 5 / 6 | 599,394 / 173,305 / 66,791 / 29,222 / 9,700 / 3,619 | 233,888 / 69,942 / 28,485 / 13,782 / 6,747 / 3,499 |
| GPU rows | 1,333,479 | 569,084 |
| GPU tiles carrying 1 / 2 / 3 / 4 rows | 609,094 / 176,924 / 66,791 / 42,541 | 240,635 / 73,441 / 28,485 / 24,028 |

Seed 173 selected 112+16 CPU-active groups (130 singletons, 20 doubletons) and 92+36 GPU groups. The latter exclude 20 groups whose rounded resident width would not reproduce the original full cap. All 128 selected caps were reproducible. The schedule preserves shape and ordering, not real expert identities or cache history. Supplemental T1–8 spans widths the sample missed.

## What the CPU proved

The stock AVX2 object reproduced exactly. Only that member changed in each private quant archive. Disassembly found 8 and 32 VEX YMM `VPDPWSSD` sites in the new one-row and four-row symbols respectively, zero in either AVX2 control. Each unsigned–signed byte pair is bounded by 3,840, and the scaled sum by 3,870,720 per lane. The original FP32 accumulations, minimum correction, reduction, quantization and prefetch remain in place.

Stock, candidate, counted candidate, VNNI-disabled and forced-AVX2 processes agreed byte-for-byte on the 41,500,672-byte frame. Checks included independent arithmetic, guarded partial rows and tails, all 96 rotating real experts with seeded activations, the native 13-worker pool, and pinned P/E down-only projections. All 44 completed timing frames agreed as well. Offline receipt checks reproduced the shape files, archive identities, placements and frame hashes; the scoring function rejected the truncated bracket. [Procedure](../../../research/qwen4/README.md#native-q4_k-down-projection--public-51).

| SHA-256 | Value |
|---|---|
| Census | `9b5aea069f2da41183455dc8c4e72c7cb9e7467922cc60333248996c7d4d7815` |
| CPU mix | `ebcbe07db54e7356c4fa05315175bb72a1a6eab341d927dd572a41fc363ba852` |
| GPU mix | `9b9d2dcd127770d8ffcdad48134ce6e94ad3b2978b38a51281fc90dfbaf7adf8` |
| Build | `09d0ca0565061f7ef8c7dcc7d102d69cca4c4692e878c84e9d9fd6918fc7ccd0` |
| Stock | `d3efb7f2a903760ccf2242ef915b9a22469b5889e3f332668c053d641fece07b` |
| Candidate | `1ba0faeff2bd5c369f908df40b47dc28fc382298c2105a3b9db5e8a56ee6779a` |
| Parity frame | `bfa1595c3f3b97346b7524b72012d924d50a1f577533faedb66cc5e7c4236df7` |
| Interrupted journal | `f733c42433b8a1d9eacc8ebb71979a0a6c9b73333464d45970e95cc7beb64c5a` |
