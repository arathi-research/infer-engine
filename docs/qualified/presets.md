# Qwen4 presets on the serving host

**Use `qwen4-256k` for one coding session.** It is the boot default in
`picker-qwen4-boot-256k-v1`: Strata `UD-IQ4_XS` with the Dec 7 MTP draft
converted to `Q4_0`, spec 4. The 262,144-token window includes the rendered
prompt, conversation and generated output.

| Client alias | Canonical ID for switching | Slots × context | Use |
|---|---|---|---|
| `qwen4-256k` | `qwen4-strata-256k` | **1 × 256K** | Default, long sessions |
| `qwen4-duo` | `qwen4-strata-2x128k` | 2 × 128K | Main agent and one subagent |
| `qwen4-coder` | `qwen4-strata-4x128k` | 4 × 128K | Optional parallel workers |
| `qwen4-solo` | `qwen4-strata` | 1 × 128K | Shorter single-session Strata workload |
| `qwen4-fallback` | `qwen4-35b-a3b` | 1 × 128K | llama.cpp `Q4_K_M` |
| `qwen4-fallback-256k` | `qwen4-35b-a3b-256k` | 1 × 256K | Long-context llama.cpp `Q4_K_M` |

Parallel slots do **not** combine into a larger window. Each 128K session has
131,072 tokens. The llama.cpp presets are explicit alternatives, not automatic
failover targets.

[Check the active selection](../ops/serving.md) before using an alias in
[OMP](../ops/tailscale-omp.md). The catalog includes inactive models. If
necessary, [switch the shared worker](../ops/switching.md) first.

See the [coding measurements](qwen4-coding-guide.md) for historical throughput
and retention results, and the [rejection log](rejection-log.md) for alternatives
that did not qualify.
