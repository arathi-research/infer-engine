# Historical context ladder: RTX 2070

> September 2026 measurements, not infer operating instructions. For Qwen4,
> see the [current presets](../qualified/presets.md) and [switching guide](switching.md).

Host measurements for extending usable context on the RTX 2070 + ~30 GiB RAM box.
Bench load/speed pass: **2026-09-13T18:11:02Z** via `scripts/bench-context.sh`.
Needle / usability pass: same day (YaRN required for CTX > 32768).

**Scope:** speed/needle numbers below are for **Qwen2.5-Coder-7B Q5**. Other switchable mains use the same profile *ids* (`daily` / `daily-spec` / `long-gpu` / `long-ram`) via `scripts/lib-model-profiles.sh` / `switch-context.sh`, with family-specific knobs:

| Family | Train ctx (GGUF) | `daily` | `daily-spec` | `long-gpu` | `long-ram` | RoPE |
|---|---:|---:|---|---:|---:|---|
| `qwen2` (Coder) | 32768 | 32768 | 32768 + 0.5B draft | 65536 | 131072 | CLI YaRN×2/×4 + `qwen2.context_length` |
| `qwen2` (office / `Qwen2.5-7B-*`) | 32768 | 32768 | remapped → daily | 65536 | 131072 | same YaRN as Coder; **no spec** |
| `qwen2vl` (VL text GGUF) | 128000 | 32768 speed | unavailable | 65536 | **128000** | native; **no** YaRN / `qwen2.*`; mmproj absent |
| `llama` | 131072 | 32768 speed | unavailable | 65536 | **131072** | native; no YaRN ≤128k |
| `glm` (`chatglm`, Q4 only) | 131072 | **16384** | unavailable | 32768 tight | 65536 (cap) | native; no YaRN |
| `bonsai` 1.7/4B | 32768 | 32768 | unavailable | **disabled** (same CTX) | **disabled** (same CTX) | native; GGUF may bake yarn to 32k — no extra CLI YaRN |
| `bonsai` 8B / T-Bonsai 8 | 65536 | 32768 speed | unavailable | 65536 | 65536 | native; no CLI YaRN |
| `bonsaivl` (27B Q1_0) | 262144 | **16384** + mmproj | unavailable | 32768 tight | 65536 (cap, not 262144) | native; hybrid attn (full every 4th layer); no YaRN |

`daily-spec` remains **Coder-only** (0.5B draft pair). Bonsai-27B `long-gpu` 32k is **tight** on 8 GB (weights ~3.54 GiB + mmproj-Q8 ~0.59 GiB + q8 KV); hybrid `full_attention_interval=4` keeps KV far below a dense-27B estimate — left at 32k without a GPU smoke (do not steal the live Coder load). Official peak ~4.8–5.8 GiB with projector. Ternary-27B `Q2_g64` and Bonsai-2 PTQ1_0 stay off the switcher (too fat / fork binary). Qwen2.5-VL stays text-only.

## Setup

| Field | Value |
|---|---|
| Model | `Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf` |
| Binary | `~/app/llama.cpp/build/bin/llama-server` |
| NGL / FA / threads | 999 / on / 4 |
| Bench prompt | ~2048 synthetic tokens, `max_tokens=64`, temperature 0 |
| Bench port | `127.0.0.1:18080` |

Idle VRAM already includes the **preallocated** KV arena for the configured `CTX`.

### YaRN / train-ctx cap (important)

Qwen2.5 metadata has `qwen2.context_length=32768`. Without overrides, modern `llama-server` **caps `n_ctx_slot` to train length** even when `-c` is larger (KV still allocates). Long profiles must pass:

- `--override-kv qwen2.context_length=int:<CTX>`
- `--rope-scaling yarn --rope-scale <CTX/32768> --yarn-orig-ctx 32768`

`scripts/run-llama-server.sh` reads `OVERRIDE_KV` / `ROPE_*` / `YARN_ORIG_CTX`. `scripts/bench-context.sh` and `scripts/switch-context.sh` set these automatically for CTX > 32k.

## Results (allocation + short-prompt speed)

| Preset | CTX | KV type | KV residency | Load | Idle VRAM (MiB) | RSS (MiB) | Prompt tok/s | Gen tok/s | TTFT (ms) | Notes |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---|
| `daily` | 32768 | q8_0/q8_0 | GPU | ok | 6006 | 789 | 1551 | 57.9 | 1110 | control |
| `vram-64k-q8` | 65536 | q8_0/q8_0 | GPU | ok | 7038 | 806 | 1549 | 58.2 | 1111 | ~1.1 GiB free |
| `vram-64k-q4` | 65536 | q4_0/q4_0 | GPU | ok | 6142 | 805 | 1546 | 44.4 | 1114 | |
| `vram-96k-q4` | 98304 | q4_0/q4_0 | GPU | ok | 6726 | 823 | 1543 | 46.9 | 1116 | |
| `vram-128k-q4` | 131072 | q4_0/q4_0 | GPU | ok | 7310 | 840 | 1545 | 43.8 | 1115 | allocates; **fails needle** with YaRN×4 |
| `ram-128k-q8` | 131072 | q8_0/q8_0 | RAM | ok | 5430 | 4646 | 1414 | 38.4 | 1218 | short-prompt; long prompt much slower |
| `ram-256k-q4` | 262144 | q4_0/q4_0 | RAM | ok | 5758 | 4942 | 1367 | 38.0 | 1260 | capacity option; not needle-picked |

## Needle / usability

| Profile candidate | Settings | Haystack | Result | Observed speed |
|---|---|---:|---|---|
| `long-gpu` = 64k Q8 GPU + YaRN×2 | `CTX=65536` `CTK/CTV=q8_0` `KV_OFFLOAD=1` | ~41610 tokens | **PASS** (`NEBULA-7749`) | ~915 prompt tok/s, ~26 gen tok/s |
| 128k Q4 GPU + YaRN×4 | `CTX=131072` `q4_0` GPU | ~41610 tokens | **FAIL** (degenerate / wrong) | allocates @ 7310 MiB |
| `long-ram` = 128k Q8 RAM + YaRN×4 | `CTX=131072` `q8_0` `--no-kv-offload` | ~41610 tokens | **PASS** | ~730 prompt tok/s, **~5.6 gen tok/s** |

## Chosen ops profiles

| Profile | CTX | CTK/CTV | `KV_OFFLOAD` | RoPE / spec | Why |
|---|---:|---|---|---|---|
| `daily` | 32768 | q8_0 | `1` (GPU) | native | Speed default for Cursor/coding |
| `daily-spec` | 32768 | q8_0 | `1` (GPU) | draft-simple 0.5B Q4, n_max=8 | Opt-in coding speculation (P1 GO) |
| `long-gpu` | 65536 | q8_0 | `1` (GPU) | YaRN×2 | Highest **needle-usable** on-GPU window |
| `long-ram` | 131072 | q8_0 | `0` (RAM) | YaRN×4 | ≥128k usable; expect gen cliff on i7-6700 |

`vram-128k-q4` was an allocation ceiling (~7310 MiB), not a usable profile:
Q4 KV + YaRN×4 failed retrieval. `ram-256k-q4` loaded but was not selected.

## Interpretation for the 2070

- `daily` was the non-speculative 32K default. The opt-in `daily-spec`
  improved code generation by [about 21%](speculative-gates.md).
- `long-gpu` doubled usable context while keeping KV in GPU memory.
- `long-ram` offered 128K capacity but dropped to ~5–6 tok/s at a ~41K prompt.
- The `ninfer-2070` GEMM and PCIe KV pager experiments were parked. See the
  [historical capacity notes](long-context-ops.md).

The original `bench-context.sh` sweep stopped the service and restored
`daily`. It is not a read-only diagnostic for the current host.
