# Public 165 · A matched 9,379-slot loader comparison

[Issue #165](https://github.com/arathi-research/infer-engine/issues/165) · [Plan](https://github.com/arathi-research/infer-engine/issues/1#issuecomment-8193701983) · [Measured revision](https://github.com/arathi-research/infer-engine/commit/ce74b8affc4330938c9a194cc28ff6bfb580724c) · [Checks](https://github.com/arathi-research/infer-engine/actions/runs/52579913197)

**Retain.** The installed loader supports a fixed expert-cache size and an allocator-local way to skip the huge-page request. The conservative capacity arithmetic clears every bound. That does not clear the previous page-outs or predict a quiet start.

## Matched plans

The control retains the original CPU complement (`--resident-experts`); the candidate uses a full pinned backing arena without that option, with `STRATA_NO_ARENA_THP=1` in its private environment only. Both request `--expert-cache 9379`, the same 2,048 MiB reserve setting, solo 262,144-token context and the same CPU pool and model inputs. The earlier autosized comparison gave the complement 19 more GPU slots. An explicit setting avoids that difference but still requires proof of the actual native count and free VRAM. It is not a request for automatic sizing.

The executable contains the explicit option and the allocator opt-out banner. The source pair is `src/program/generate.cpp` and `src/core/pinned.cu`; fingerprints below. The private test must see the exact capacity, one unambiguous placement, full 16.25 GiB pinning for the candidate and the skip banner, not an automatic resize, regular huge-page request or fallback. This declines `MADV_HUGEPAGE` for that arena; it neither disables THP globally nor guarantees a physical page size. A later comparison tests a joint change, not the causal effect of THP alone.

## Historical capacity screen only

| Start | Prior slots | Additional retained (MiB) | With transient (GiB) | Host floor (GiB) | Worker ceiling (GiB) | VRAM observed min (MiB) | Swap bytes | Fits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 9398 | 16670.9 | 18.280 | 23.525 | 33.969 | 1960 | 0 | True |
| B1 | 9379 | 0.0 | 2.000 | 34.284 | 23.165 | 1976 | 0 | True |
| B2 | 9379 | 0.0 | 2.000 | 34.201 | 23.157 | 1976 | 0 | True |
| A2 | 9398 | 16670.9 | 18.280 | 23.484 | 34.029 | 1960 | 0 | True |

Charge 2 GiB transient headroom in every row. Starting from the complement, also charge the entire arena without subtracting anything replaced and the 19 extra host blobs; starting from the previous full arena do not charge it twice. Bounds: at least 8 GiB host available and 1,536 MiB GPU free, at most 53 GiB worker peak and no worker swap. These are arithmetic bounds on previous observations, not live resource guarantees. [Public 138](public-138.md) remains unsafe; its timings are excluded. Both original sealed campaign manifests were revalidated against their recorded plans and closed journals. No new worker, GPU claim, kernel change or deployment.

## Reproduction

Run [`deep256_matched_loader.study`](../../../research/qwen4/deep256_matched_loader.py) on the original private directory for [public 138](public-138.md). Reopen the pinned receipts, not an inferred schedule or new run. The focused local checks passed (88 tests); portable CI also passed on the measured revision.

- Public 138 plan SHA-256: `57a9b38c5032873bc6c308f420380dcda0967d163395a08bda87005dfe3c171a`
- Public 138 journal SHA-256: `c9dc1b5503672ef775862b0e0cedcc93a0bd66a37b4971149e2ba02a4dee60a6`
- Public 138 evidence SHA-256: `30aa90e21d4d42177734b6cc5bfc2fa1f34774df90ce5cb018608c44072570b8`
- Control SHA-256: `81f627fb0ff404057553d0ac68c99891db72555c58b97bfe43f21e3b024b8470`
- Candidate SHA-256: `c6ef44bebea1c9db6ec36b5453b45e090e5355f8531a6efc142ed082ec14b247`
- Executable SHA-256: `154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3`
- Allocator SHA-256: `b5c25e92ad63b09d3fad20ad4ba873f755cd71d0d851a35d7805741ea53f7ba2`
- Program SHA-256: `47301dfbd79d5e8eb564fe689c5f3021a0a11945e64147d6216cc6881401809d`
- Aggregate SHA-256: `d254c6aba3ffa166abacd0718c0f05c84052160119b2e3518515d6f8e3e5c3ea`
