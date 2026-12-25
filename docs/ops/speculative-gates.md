# Historical speculative decoding gates: RTX 2070

> These Qwen2.5 measurements predate Qwen4. The thresholds and `daily`
> profiles below do not apply to infer. See the [current presets](../qualified/presets.md)
> and [qualification floors](floors-and-locks.md).

Generated **2026-09-13T20:49:16Z** (P1 draft pass) by `scripts/bench-spec.sh`.
P0 ngram pass earlier the same day (same harness).

## Setup

| Field | Value |
|---|---|
| Target model | `Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf` |
| Binary | `~/app/llama.cpp/build/bin/llama-server` @ `3057bb66` |
| Profile | daily-like: CTX=32768, Q8 KV GPU, NGL=999 |
| Bench | ~2048 prompt tokens, `max_tokens=128`, temperature 0, median of 3 timed runs (+1 warmup) |
| Draft (P1) | `Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf` (~380 MiB) and Q8_0 (~507 MiB) |

Gate criteria (replan):

| Phase | GO | WEAK | NO-GO |
|---|---|---|---|
| P0 ngram | ≥15% gen + smoke PASS | 5–15% | <5% or quality fail |
| P1 draft | FIT (≥200 MiB headroom) + ≥20% gen + smoke PASS | 10–20% | OOM / <10% after two quants |

## P0 — ngram-simple

| Case | Prompt | Idle VRAM | Gen tok/s | Smoke | vs baseline |
|---|---|---:|---:|---|---|
| `baseline-pad` | pad | 6006 | 59.65 | PASS | — |
| `baseline-code` | code | 6006 | 58.38 | PASS | — |
| `ngram-default-pad` | pad | 6006 | 59.44 | PASS | −0.4% |
| `ngram-default-code` | code | 6006 | 58.33 | PASS | −0.1% |
| `ngram-tuned-pad` (n=8,m=32) | pad | 6006 | 59.26 | PASS | −0.7% |
| `ngram-tuned-code` | code | 6006 | 57.74 | PASS | −1.1% |

**P0 verdict: NO-GO** — flat to slightly slower; smoke PASS. Do **not** ship an ngram profile. Proceeded to P1.

## P1 — draft-simple (0.5B)

| Case | Prompt | Idle VRAM | Gen tok/s | Draft n / accepted | Smoke | vs baseline |
|---|---|---:|---:|---|---|---|
| `baseline-pad` | pad | 6006 | 59.79 | — | PASS | — |
| `baseline-code` | code | 6006 | 58.57 | — | PASS | — |
| `draft-q4-pad` n_max=4 | pad | 6800 | 33.77 | 28/6 | PASS | **−43.5%** |
| `draft-q4-code` n_max=4 | code | 6800 | 70.29 | 154/88 | PASS | **+20.0% GO** |
| `draft-q4-n8-code` n_max=8 | code | 6800 | 71.06 | 243/96 | PASS | **+21.3% GO** |
| `draft-q8-code` n_max=4 | code | 6928 | 68.47 | 154/88 | PASS | +16.9% (WEAK vs 20%) |

Fit: idle **6800 MiB** with Q4 draft → ~**1392 MiB** free (≥200 MiB). Acceptance on code ≈ **39–57%** (not pathological). Q8 draft fits but loses to Q4 on this host.

**P1 verdict: GO** for coding workloads with Q4_K_M draft + `--spec-draft-n-max 8`. Unstructured pad prompts regress — speculation stays opt-in.

## Shipped profile

| Profile | Settings | When |
|---|---|---|
| `daily` (default) | no speculation | original 2070 default |
| `daily-spec` | `SPEC_TYPE=draft-simple`, draft=`…-0.5B-…-Q4_K_M.gguf`, `SPEC_DRAFT_N_MAX=8`, `SPEC_DRAFT_NGL=999`, CTX=32k | coding / FIM-shaped prompts |

The 2070 Cursor router mapped `gpt-4o-mini-spec` to `daily-spec`; the
backend retained the actual GGUF alias.

## P2 CUDA graphs (final pass, measured)

Build has `GGML_CUDA_GRAPHS=ON`. RTX 2070 is sm_75 (≥ Volta), so CUDA graphs are **default-eligible** (no extra CLI flag). Remeasure 2026-09-13 (code prompt, median of 3):

| Case | Gen tok/s | vs graphs-on |
|---|---:|---|
| daily graphs on (default) | 58.62 | — |
| daily `GGML_CUDA_DISABLE_GRAPHS=1` | 58.46 | −0.3% |
| daily-spec graphs on | 73.28 | — |
| daily-spec graphs off | 72.93 | −0.5% |

**P2 verdict: SKIP ship** — already on; forced-off is flat (<5% gate). No env/unit change. See the [2070 configuration](../legacy/best-known-config.md).

### Final-pass draft retune (same day)

| Case | Gen tok/s | vs daily ~58.5 |
|---|---:|---|
| Q4 `n_max=8` (shipped) | **70.9** | **+21% keep** |
| Q4 `n_max=12` | 65.7 | +12% (worse than n8) |
| Q4 `n_max=16` | 52.0 | −11% NO-GO |
| Q8 `n_max=8` | 66.3 | +13% (fits, loses to Q4) |

`--cache-reuse 256` vs default: no clear TTFT win when exact prompt-cache already hits. **SKIP.**

## Original harness

`bench-spec.sh` ran `baseline,ngram` followed by `baseline,draft,draft-q8`
with the two 0.5B draft files listed above. Its restore target was the
non-speculative `daily` profile, not the infer boot preset.
