# Best-known config (RTX 2070 / infer-server)

Definitive ops snapshot for local **Qwen2.5-Coder-7B Q5_K_M** on this host.
Generated **2026-09-13** after the final safe-wins pass (`scripts/bench-final-pass.sh` + graphs remeasure).
Do **not** revive greenfield ninfer GEMM / KV pager work from here.

## Recommended setup

| Role | Profile | How to select | Why |
|---|---|---|---|
| **Default / general** | `daily` | UI button **Daily**, or `:8090` id `gpt-4o-mini` | Sacred default: 32k, Q8 KV on GPU, FA on, **no speculation** |
| **Cursor coding (recommended)** | `daily-spec` | UI **Daily Spec**, or `:8090` `gpt-4o-mini-spec` | Same window + 0.5B Q4 draft; **+21% gen** on code-shaped prompts |
| **~64k context** | `long-gpu` | UI **Long GPU**, or `:8090` `gpt-4o-mini-long` | Needle-validated YaRN×2, Q8 KV on GPU |
| **~128k context** | `long-ram` | UI **Long RAM**, or `:8090` `gpt-4o-mini-long-ram` | YaRN×4, Q8 KV in RAM; expect gen cliff on i7-6700 |

**Default service state must stay `daily`** unless operators deliberately leave something else hot.
For Cursor agent/coding sessions, pick **`gpt-4o-mini-spec`** (or the Daily Spec button) — speculation stays opt-in because pad/chat prompts can regress.

### Live stack (locked)

| Knob | Value |
|---|---|
| Target GGUF | `Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf` |
| Draft GGUF (`daily-spec`) | `Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf` |
| Binary | `~/app/llama.cpp/build/bin/llama-server` (CUDA, `GGML_CUDA_GRAPHS=ON`, sm_75) |
| Bind | llama `127.0.0.1:8080`; Cursor via router `127.0.0.1:8090/v1` |
| `NGL` / `FA` / threads | `999` / `on` / `4` |
| Daily CTX / KV | `32768`, `CTK/CTV=q8_0`, `KV_OFFLOAD=1` |
| Batch | `BATCH=512` `UBATCH=256` |
| Spec (`daily-spec`) | `SPEC_TYPE=draft-simple`, `SPEC_DRAFT_N_MAX=8`, `SPEC_DRAFT_NGL=999` |

Keep **flash-attn on** with quantized KV (`q8_0`). Do not turn FA off for these profiles.

### How to switch

```bash
# CLI
./scripts/switch-context.sh daily|daily-spec|long-gpu|long-ram
./scripts/switch-context.sh status

# One-click UI
xdg-open http://127.0.0.1:8090/     # or /ui

# Cursor: Override Base URL → http://127.0.0.1:8090/v1
# Add model ids: gpt-4o-mini, gpt-4o-mini-spec, gpt-4o-mini-long, gpt-4o-mini-long-ram
# (see cursor-local-llm.ui.json)
```

Profile changes restart `infer-qwen` (~10–30s). First token after a switch waits for that restart.

## Frozen baselines (final pass, code-like prompt)

Harness: ~2048-token code-shaped prompt, `max_tokens=128`, temperature 0, median of 3 timed runs (+1 warmup), CTX=32k Q8 KV GPU, FA on.

| Profile | Idle VRAM | Gen tok/s (median) | Smoke | Notes |
|---|---:|---:|---|---|
| `daily` (graphs default) | 6006 MiB | **58.5** | PASS | Control |
| `daily-spec` Q4 `n_max=8` | 6800 MiB | **70.9** | PASS | **+21%** vs daily; draft 243 / accepted 96 |

Earlier P1 gate (same day, same harness): baseline code **58.57**, draft-q4-n8 **71.06** (+21.3%). Numbers agree within noise.

## What was tried this pass

### CUDA graphs — SKIP (already on; <5% vs forced off)

- Build has `GGML_CUDA_GRAPHS=ON`. Turing sm_75 ≥ Volta gate, so CUDA graphs are **eligible and default-on** (no extra CLI flag).
- Remeasure with `GGML_CUDA_DISABLE_GRAPHS=1` vs default:

| Case | Gen tok/s | Δ vs graphs-on |
|---|---:|---|
| daily graphs on | 58.62 | — |
| daily graphs off | 58.46 | **−0.3%** |
| daily-spec graphs on | 73.28 | — |
| daily-spec graphs off | 72.93 | **−0.5%** |

Gate was ≥5% gen win to ship a change. **No config change** — leave default graphs enabled; do not document a “enable graphs” knob.
### Draft tuning — keep Q4 `n_max=8`

| Case | Gen tok/s | vs daily 58.5 | Verdict |
|---|---:|---|---|
| Q4 `n_max=8` (shipped) | **70.9** | **+21%** | **keep** |
| Q4 `n_max=12` | 65.7 | +12% | worse than n8 |
| Q4 `n_max=16` | 52.0 | −11% | NO-GO |
| Q8 `n_max=8` | 66.3 | +13% | fits (~6928 MiB) but loses to Q4 |

No profile change. `switch-context.sh` `daily-spec` stays at Q4 + `SPEC_DRAFT_N_MAX=8`.

### `--cache-reuse` — SKIP

`llama-server --cache-reuse N` exists (KV shifting; needs prompt caching). Measured cold→warm TTFT with a shared ~1.5k-token prefix:

| Setting | Cold TTFT med | Warm TTFT med |
|---|---:|---:|
| `--cache-reuse 0` (default exact cache only) | 41.0 ms* | 41.3 ms* |
| `--cache-reuse 256` | 40.9 ms* | 41.1 ms* |

\*After the first establish request, timings show large `cache_n` (exact prompt-cache hit). No clear TTFT win from enabling `--cache-reuse`. **Do not ship** into `run-llama-server.sh`. Default prompt caching already helps identical prefixes.

### Router / UI — already complete

| Surface | Status |
|---|---|
| `http://127.0.0.1:8090/` buttons | Daily, **Daily Spec**, Long GPU, Long RAM |
| `GET /v1/models` | `gpt-4o-mini`, **`gpt-4o-mini-spec`**, `gpt-4o-mini-long`, `gpt-4o-mini-long-ram` |
| `cursor-local-llm.ui.json` | lists all four ids |

No code change required this pass.

## Previously tried / rejected (do not revive)

| Item | Verdict | Where |
|---|---|---|
| ngram-simple speculation | **NO-GO** (~0% / slight loss) | [speculative-gates.md](../ops/speculative-gates.md) |
| Draft on pad/chat prompts | Regresses badly (−40%+) — keep **opt-in** | same |
| Q8 draft over Q4 | Fits but slower than Q4 | same |
| 128k Q4 KV on GPU | Allocates; **fails needle** | [context-ladder.md](../ops/context-ladder.md) |
| long-ram autoresearch | Exhausted; no further cheap wins | [autoresearch-result.md](./autoresearch-result.md) |
| ninfer GEMM / KV pager | **PARKED / NO-GO** | [long-context-ops.md](../ops/long-context-ops.md) |

## Host notes (sudo; non-blocking)

Still observed after this pass:

| Item | Current | Optional (needs root) |
|---|---|---|
| NVIDIA persistence | **Disabled** | `sudo nvidia-smi -pm 1` |
| CPU governor | **powersave** | `sudo cpupower frequency-set -g performance` |

These were not required to ship the profiles above. Apply when convenient for slightly steadier clocks / fewer driver re-init stalls; do not block coding on them.

## Service state checklist

```bash
systemctl --user status infer-qwen.service infer-context-router.service
./scripts/switch-context.sh status          # expect CONTEXT_PROFILE=daily
./scripts/smoke-test.sh
curl -sS http://127.0.0.1:8090/v1/models    # four ids including gpt-4o-mini-spec
# optional coding profile:
./scripts/switch-context.sh daily-spec && ./scripts/smoke-spec.sh
./scripts/switch-context.sh daily           # restore default when done
```

Reproduce final-pass numbers:

```bash
./scripts/bench-final-pass.sh               # stops unit; restores daily
# logs: .bench-logs/final-pass/
```

## Related docs

- [../ops/context-ladder.md](../ops/context-ladder.md) — CTX / KV / YaRN ladder + needle picks
- [../ops/speculative-gates.md](../ops/speculative-gates.md) — ngram NO-GO, draft GO
- [../ops/long-context-ops.md](../ops/long-context-ops.md) — long-ram ops; ninfer parked
- [LOCAL-LLM-ON-2070.md](./LOCAL-LLM-ON-2070.md) — day-to-day host notes
- [../../README.md](../../README.md) — engine README / modern ops map
