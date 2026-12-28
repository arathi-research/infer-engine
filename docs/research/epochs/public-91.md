# Public 91 · Fixed-input Qwen4 verifier

**Retain stock.** The two controls had identical verifier inputs. Their first differing output was at layer 9 of the last prompt row, before any six-row draft. All 85 full logit vectors differed bitwise, but 84/85 greedy choices agreed and the exception was outside the committed prefix. Both would accept 48/70 drafts. The gate stopped at A2: CTA256 never ran, so no speed or quality comparison is supported.

## What changed between stock runs

Identical token IDs did not reproduce identical numerical state. On the first verifier row (window 0, position 192), the first differing post-layer fingerprint was at layer 9. Across **all** rows, layers 0–8 matched and layers 9–38 differed. That is 2,550 differing vectors out of 3,315. Coordinates are zero-based. The last layer (39) is not tapped.

| Observation | A1 | A2 |
| --- | ---: | ---: |
| GPU expert slots | 9,398 | 9,398 |
| Resident hits out of 27,200 lookups | 25,973 | 25,967 |
| Experts exchanged with VRAM | 225 | 226 |
| Pre-substitution picks matching the 63 reference tokens | 62 | 62 |
| Drafts the unforced choices would accept out of 70 | 48 | 48 |
| Drafts actually committed under forcing out of 70 | 48 | 48 |

The only changed pick was window 4, row 3, position 211. That window committed rows 0–2. The rejected row mattered to numerical parity, not to the emitted continuation. All 63 committed-position picks agreed between workers. A changed vector hash says at least one bit changed; it does not measure error magnitude.

### Interpretation and next test

The first discrepancy predates the first six-row draft. It does **not** locate a faulty kernel: position 192 is the first captured verifier input, not the beginning of prompt processing. A tap includes the residual and applied feed-forward output. The different expert-hit and exchange totals are request-wide observations, not proof of what happened at that boundary. [Public 41](public-41.md) also saw an early layer-9 difference, under a different prompt and a deliberate placement change.

Both startups selected the same CPU sharing limits for prompt processing (chunks up to 3,072 tokens, experts handling up to eight tokens). That policy does not prove which processor took an individual expert. [Public 42](public-42.md) found that CPU and GPU expert arithmetic can differ.

Repeat the fixed tape with only `STRATA_PREFILL_CPU_SHARE=0` changed. Confirm actual prompt expert placement and compare the first one-row state before any T6 work. If it still drifts, isolate GPU-only decode misses separately. Keep the two-stock gate before CTA256. The engine's combined deterministic mode changes both paths, so it would not separate them.

## Fixed work

[Issue #91](https://github.com/arathi-research/infer-engine/issues/91) · [PR #92](https://github.com/arathi-research/infer-engine/pull/92) · [reservation](https://github.com/arathi-research/infer-engine/issues/91#issuecomment-8167624731)

[Public 89](public-89.md) saw different draft counts and answers even across two stock runs. This diagnostic removes adaptive proposal selection from the comparison. It asks whether the verifier gives the same results **before** the engine substitutes a known continuation. It does not time natural decoding or score a model answer.

- RTX 3090, i7-14700, Qwen4 35B-A3B IQ4_XS, one 262,144-token slot, K8V4, automatic placement, 13 pool workers, MTP loaded. No prefix reuse.
- First coding writer from public 89 (`utf8-clipping`), 193 prompt tokens. Freeze the existing fenced reference and end-of-turn token (63 tokens in total). Start with one prompt row, then 14 windows of six rows. Each takes the last committed token and five fixed proposals. Alter the third proposal on even windows to revisit rejected positions. Commit lengths alternate six and three; the last commit clips to two.
- Compare 85 verifier rows per complete worker, including the 22 rows outside the committed prefix. Per row: exact position and input, unforced greedy choice, all 248,320 FP32 logits and 39 post-layer vectors of width 2,048. Record how many proposals the unforced choices would accept separately from the forced prefix.
- Fresh controls A1 and A2 before CTA256 B1 and B2, then a final A3. Each must match A1. Stop on the first disagreement, incomplete evidence or safety violation. A carries stock projections, B changes only the two T6 projection widths. Both use the same diagnostic generator. Candidate dispatch must be demonstrated **inside each measured T6 window**, not just at startup.

## Recovery

[Verified handback](https://github.com/arathi-research/infer-engine/issues/91#issuecomment-8167681624). Charged 80.198 s including recovery. The two collectors paused for 82.026 s. No paging in 81 samples, no worker swap or OOM. Minimum free VRAM across the two workers was 1,962 MiB and minimum available host memory was 41.63 GiB. Raw capture and continuation files were removed. The original 256K serving profile returned in a fresh process. Both authenticated APIs and all seven service checks passed; no trial unit remained. No deployment.

## Reproduction

[Measured source](https://github.com/arathi-research/infer-engine/commit/37b46236c8f75e45a38a7080294ba159290216cf) · [both draft checks](https://github.com/arathi-research/infer-engine/actions/runs/52407302957) · [replay guide](../../../research/qwen4/README.md#fixed-verifier-inputs--public-91)

137 focused portable tests and 66 controller checks passed. The previous decision replayed byte-for-byte. The device-free build reproduced the installed link and independently rebuilt both private images. The 1,414-input plan binds the source, launch configuration, prompt, continuation and previous generation. One 480-second ticket includes a 180-second recovery reserve. No second attempt.

| SHA-256 | Fingerprint |
| --- | --- |
| Production engine | `154007b88ddd2f0751fd56f3b9aafe11fc94f6f8722a5b30b42b3a4705b608d3` |
| Private control A | `d885131b70565ce6156ef0862ee8458321e880d2b957e0f45e05eed696373d46` |
| Private CTA256 B | `0d3995d6f649fcfb7fa70a23a830f550c51b5f617fc9117a8eb5973f0e55adfd` |
| CTA256 object | `dce291a59ee5238dcbd376396d3639d1512bb930de401ff35ec5d76b3cfc200d` |
| Build receipt | `675cde3561b67cdfbfb53b3016ec94c283b1e48379cd292a481a104dad2dc874` |
| Frozen plan | `0dce6f8fd678ea154e8b2f8ec26b598ab83a3b94df31035000c29d14abb07984` |
| Journal | `b850960f6a6ddf7fe7f91db0015a1e83155f1b86928230705f8ebdbbb2b3f27d` |
| Evidence seal | `46a31e1987cb5226e58569175f1ad328a8ff5b4fb3ef8679586cd6b808ef5b7c` |
| Decision file | `041c33e1275e26882a88c8d08e9cc2351e780aa11ceed50c12aeebf8ffb0c073` |
| Stock return receipt | `2f68cc60a44249e00a2d0f72f7cc664ed52ebea33eed56a204250bfb8e2c9e55` |

The released private evidence reproduced the decision byte-for-byte. The plan and evidence use the campaign's canonical digests. Token-level fingerprints remain private.
