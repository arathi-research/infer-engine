# Glimmer and Qwen4 presets on the serving host

**Use `glimmer-solo` for coding and occasional subagents.** It is the boot
default in `picker-glimmer-v1`. Concurrent requests queue on its one slot.
Use Duo if two long sessions must progress independently. Both load Muse
Glimmer 1.5 30B Q4_K; each 262,144-token window includes the rendered prompt,
conversation and generated output. Duo reuses prompts within each slot, not
through a shared cross-session cache.

| Client alias | Canonical ID for switching | Slots × context | Use |
|---|---|---|---|
| `glimmer-solo` | `glimmer-30b-dflash-256k` | **1 × 256K** | Default, DFlash-2 |
| `glimmer-duo` | `glimmer-30b-ngram-2x256k` | **2 × 256K** | Parallel sessions, n-gram 4/8 |
| `qwen4-256k` | `qwen4-strata-256k` | 1 × 256K | Strata UD-IQ4_XS, MTP spec 4 |
| `qwen4-duo` | `qwen4-strata-2x128k` | 2 × 128K | Main agent and one subagent |
| `qwen4-coder` | `qwen4-strata-4x128k` | 4 × 128K | Optional parallel workers |
| `qwen4-solo` | `qwen4-strata` | 1 × 128K | Shorter single-session Strata workload |
| `qwen4-fallback` | `qwen4-35b-a3b` | 1 × 128K | llama.cpp `Q4_K_M` |
| `qwen4-fallback-256k` | `qwen4-35b-a3b-256k` | 1 × 256K | Long-context llama.cpp `Q4_K_M` |

Parallel slots do **not** combine into a larger window. Each 128K session has
131,072 tokens. Switching is explicit; there is no automatic failover.

[Check the active selection](../ops/serving.md) before using an alias in
[OMP](../ops/tailscale-omp.md). The catalog includes inactive models. If
necessary, [switch the shared worker](../ops/switching.md) first.

See the [coding measurements](qwen4-coding-guide.md) for historical throughput
and retention results, and the [rejection log](rejection-log.md) for alternatives
that did not qualify.
