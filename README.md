# infer-engine

OpenAI-compatible inference on **infer** (RTX 3090, 24 GiB VRAM, 64 GiB RAM). The picker serves one model at a time. The boot preset is **`qwen4-256k`**, a single 262,144-token Strata session with Qwen4 35B-A3B IQ4_XS and an MTP draft.

## Use the server

1. Open the picker on [this host](http://127.0.0.1:8090/) or at `http://<your-tailnet-host>:8090/`, substituting your own host. Check the active preset before sending work.
2. Use the matching alias in your client. For OpenAI-compatible clients append `/v1` to the picker URL and configure the bearer in the client's credential store. Don't connect directly to the private backend on `:8080`.
3. For parallel agents, select **`qwen4-coder`** in the picker first. A switch reloads the model and does not change the boot default.

```bash
# On the serving host: inspect the service without printing credentials.
~/dev/infer-deploy/bin/status

# On a client with the infer provider configured, while the default is active:
omp --model infer/qwen4-256k --thinking high
```

| Client alias | Picker preset | Slots × context | Use |
| --- | --- | --- | --- |
| `qwen4-256k` | `qwen4-strata-256k` | 1 × 256K | Boot default, long conversations |
| `qwen4-coder` | `qwen4-strata-4x128k` | 4 × 128K | Parallel agents |
| `qwen4-duo` | `qwen4-strata-2x128k` | 2 × 128K | Main session and one worker |
| `qwen4-solo` | `qwen4-strata` | 1 × 128K | Shorter single sessions |
| `qwen4-fallback` | `qwen4-35b-a3b` | 1 × 128K | llama.cpp |
| `qwen4-fallback-256k` | `qwen4-35b-a3b-256k` | 1 × 256K | llama.cpp |

## Work on the project

This is the host-specific source tree, **not** a standalone installer. Keep the checkout at `~/dev/infer-server`. Deployment is separately managed and is not included in this repository; editing this checkout does not update a running copy.

| Area | Start here |
| --- | --- |
| Runtime and routing | [Architecture](docs/architecture.md) · [Scripts](scripts/README.md) · [Service units](systemd/) |
| Operations | [Serving](docs/ops/serving.md) · [Switching](docs/ops/switching.md) · [Tailscale and OMP](docs/ops/tailscale-omp.md) |
| Safety | [Resource floors and locks](docs/ops/floors-and-locks.md) · [Qualified presets](docs/qualified/presets.md) |
| Monitoring | [Local evidence and offline reports](observability/README.md) · [Prometheus and Grafana](observability/monitoring/README.md) |
| Research | [Epoch changelog](docs/research/CHANGELOG.md) · [Epoch workflow](research/README.md#one-issue-and-one-pr-per-epoch) · [Experiment results](docs/research/INDEX.md) · [Offline tests and profiling](research/qwen4/README.md) |
| Previous hardware | [RTX 2070 notes](docs/legacy/README.md) — not the current installation procedure |

## Releases

No public releases are currently available. Source changes do not install a model or change the live picker. [Strata CUDA sources](https://github.com/arathi-research/Strata/tree/main/engine/src/kernels/cuda) and [archived kernel experiments](https://github.com/arathi-research/Strata/tags) are maintained separately. An experiment in this repository is **not** a qualified preset.

Keep model files, private prompts, credentials, profiler exports and raw measurements outside Git. Never run a GPU benchmark against a busy picker.
