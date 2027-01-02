# infer-engine

`engine/` is a standalone command-line inference engine for Qwen4 35B-A3B IQ4_XS. It tokenizes locally and runs inference directly using Strata's low-level libraries. It does not launch a server, invoke the Strata executable, or change the separately managed serving setup.

## Build and run the standalone engine

Use Linux x86-64, GNU Make 4.3+, a C++20 compiler supported by CUDA 12.8, and an NVIDIA driver for an SM86 GPU (such as the RTX 3090). The engine also needs json-c and PCRE2 headers and the `libjson-c.so.5` and `libpcre2-8.so.0` runtime libraries.

Check out [Strata at `3c7556d8b940b6547927767161afed78926ca7e6`](https://github.com/arathi-research/Strata/tree/3c7556d8b940b6547927767161afed78926ca7e6), including its submodules. Use matching Release CUDA archives and headers from that checkout: `q4_lite` geometry, SM86, eight-token verifier windows, native experts and Strata CPU quantization. If you don't already have them, build just the library targets with CMake and Ninja. Set `STRATA_SRC` to the checkout root and `STRATA_BUILD`, `CUDA_ROOT` and `OUT` to absolute paths:

```bash
cmake -S "$STRATA_SRC/engine" -B "$STRATA_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_ENABLE_HIP=OFF -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON \
  -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_WINDOW_MAX_T=8
cmake --build "$STRATA_BUILD" --target strata_prefill strata_pf_own

make -C engine OUT="$OUT" STRATA_SRC="$STRATA_SRC" \
  STRATA_BUILD="$STRATA_BUILD" CUDA_ROOT="$CUDA_ROOT"
```

Use the same host compiler for both builds. If dependency headers are outside the standard include paths, pass `CPPFLAGS="-I/path/to/deps/usr/include"` to Make. The default output directory is `engine/build/`; use a separate `OUT` for each build configuration. The build writes `infer-engine` and `infer-engine.map`. Add `compdb` to the same Make invocation to export `compile_commands.json` instead of building, then point clangd at `--compile-commands-dir="$OUT"`. `make -C engine test` runs CPU checks with C++20 and Python 3, without Strata, CUDA or model files.

Bring the matching prepared `q4_lite` pack directory (including its tokenizer and expert profile), native `trunk40.gguf`, and the source GGUF shard containing the PLE tensors. These files are not included. Supply all three paths for inference:

```bash
"$OUT/infer-engine" --pack "$PACK" --native "$NATIVE_GGUF" --ple-gguf "$PLE_GGUF" \
  --prompt "What is a prime number?" --max-tokens 64
```

Omit `--prompt` to read stdin; use `--json` for token IDs and stop metadata. `--tokenize` only needs the pack and does not initialize CUDA. See `--help` for the other options.

The engine is text-only, greedy and single-session, with up to 262,144 tokens of context and no MTP or draft decoding. `--expert-slots` defaults to 4096 and accepts explicit integers from 0 to 10240; 0 puts experts on the CPU but still requires the GPU for the rest of the model. This is not a serving preset, and it makes no throughput or long-context quality claim.

The regular engine also offers opt-in `--expert-slots auto` for conservative static placement based on available memory and the expert profile, capped at 9350 slots. It requires 13 workers, rejects inherited `STRATA_*` overrides, and cannot be used with tokenization or boundary capture; both prefill modes and guarded studies are supported. It sizes once, not adaptively, and uncached expert misses still execute on the CPU. Memory estimates are conservative, not reservations: unavailable telemetry, insufficient headroom or a failed fenced headroom check stops inference rather than retrying with a smaller cache. Placement telemetry is emitted to stderr as JSON lines prefixed `placement `.

Without session mode, `--requests-file` takes a nonempty JSON array of independent requests, each with just `prompt` and a positive integer `max_tokens`. It returns one JSON line per request. Boundary capture is off by default. See [single-session diagnostics](research/qwen4/README.md#single-session-diagnostics) for guarded capture, the optional builds and host-only tests.

For private, single-process experiments, opt in with `--session-cache-mib N` (1–4096) and a typed `--requests-file`. Sessions use 4096 expert slots by default, 13 workers and verifier prefill. They reject external `STRATA_*` overrides and cannot be combined with auto placement, batched prefill, tokenization, boundary or study capture. Optional `--guarded` and `--json` are supported. Session mode does not change the separately managed server or provide multi-tenant isolation.

Each typed row has exactly `op`, `owner`, `workspace`, `revision`, `share`, `branch`, `prompt`, `generation`, `cut` and `max_tokens`. Scope identities must match exactly for cache reuse; `share` explicitly permits sharing a prefix cut, not unrelated branches' suffixes. Append also requires the same private branch. `reset` clears the cache and starts a fresh chat prompt. `split` runs a cold prefix and suffix, `save` captures the prefix, `restore` captures and restores it, and `reuse` looks up that exact prefix or runs cold on a miss. Their `cut` is a token count strictly inside the encoded prompt. `append` continues the current session; `replay` is a cold control allowed only immediately after reset. Both use `cut: 0` and encode `prompt` as raw continuation text, without a chat template or special-token parsing. A pending output token is consumed once before that text. Other operations encode a normal chat prompt.

For example, save this array privately as `$REQUESTS` and run the command below with the same model paths as above:

```json
[
  {"op":"reset","owner":"local","workspace":"demo","revision":"r1","share":"s1","branch":"b1","prompt":"Explain prime numbers briefly.","generation":1,"cut":0,"max_tokens":8},
  {"op":"append","owner":"local","workspace":"demo","revision":"r1","share":"s1","branch":"b1","prompt":" Please give an example.","generation":1,"cut":0,"max_tokens":8}
]
```

```bash
"$OUT/infer-engine" --pack "$PACK" --native "$NATIVE_GGUF" --ple-gguf "$PLE_GGUF" \
  --requests-file "$REQUESTS" --session-cache-mib 512
```

The file is limited to 8 MiB and 32 rows, with at most 8192 requested output tokens in total. Output adds per-request session counters to the usual JSON lines. Cache images remain in process memory; keep request files and output private. This experiment makes no speed or quality claim.

The [recurrent-state placement experiment](research/qwen4/README.md#native-gdn-placement--public-217) uses `--session-gdn host` or `--session-gdn device` only with a guarded 256K session and a 512 MiB cache. Both modes verify the restored state before use. Omitting the option keeps the original RAM path and output format. The native build now uses `nvcc` from `CUDA_ROOT` to compile the SM86 verifier; the CPU tests still need no CUDA installation.

The [first-prediction comparison](research/qwen4/README.md#native-first-prediction--public-219) and [twelve-repair qualification](research/qwen4/README.md#native-repair-qualification--public-221) add `--session-first` to that guarded host mode. Only this session mode permits `--expert-slots 8192` as well as `4096`. It measures prompt work on `save`, `reuse` and `reset` requests. If the requested GPU cache does not fit the memory budget, the worker stops rather than reducing it.

[Answer diagnosis](research/qwen4/README.md#native-answer-diagnosis--public-223) adds `--session-probe` to compare the same prediction before and after restoring a prefix. This is a private diagnostic, not a serving preset.

The regular engine also accepts `--prefill-mode verifier|batched`; verifier remains the default. Batched prefill is experimental, single-session and greedy, without MTP. It cannot be combined with boundary capture or tokenization. For guarded studies, pair `--study-file PATH --study-id HEX` with `--guarded --requests-file PATH`, where HEX is 64 lowercase hexadecimal digits. Study capture cannot be combined with boundary capture or full expert residency, and rejects inherited `STRATA_*` environment variables. Both PATH and PATH.logits must be new files under existing directories without symlinks. They contain private request evidence and prompt-end logits; keep them private and outside Git. The guarded protocol must grant R, G and D; evidence files are closed before D. The diagnostic and reference executables do not accept these options. This experiment makes no quality or performance claim and does not change the separately managed server.

## Local native API canary

For a separate, idle GPU host, build the opt-in `infer-canary` worker with
the same toolchain and pack as above. The default CLI build does not open a
port. The [private HTTP adapter](scripts/native_canary.py) needs Python 3.11+
with `regex`, Jinja2 and the pinned Strata terminal tokenizer and template.
Use a fresh private key, never the picker's credentials. Do not start a
second copy alongside a loaded model or use a canary as the boot preset.

```bash
make -C engine OUT="$OUT" STRATA_SRC="$STRATA_SRC" \
  STRATA_BUILD="$STRATA_BUILD" CUDA_ROOT="$CUDA_ROOT" canary
(
  umask 077
  key=$(mktemp) || exit 1
  trap 'rm -f -- "$key"' EXIT
  python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$key" || exit 1
  printf 'Private client key file: %s\n' "$key"
  python3 -B scripts/native_canary.py --sdk-terminal "$STRATA_SRC/terminal" \
    --worker "$OUT/infer-canary" --pack "$PACK" --native "$NATIVE_GGUF" \
    --ple-gguf "$PLE_GGUF" --key-file "$key"
)
```

The adapter prints its ephemeral IPv4 loopback endpoint. Configure a local
client with that URL plus `/v1`, the bearer from the key file, model
`native-canary`, temperature zero and reasoning off. `GET /v1/models` and
`POST /v1/chat/completions` require authentication. One request at a time;
a concurrent generation gets 429. Plain text streams use SSE. Tool calls
and stop strings are buffered until complete. The model can **request** a
tool, never run it. Cancel by disconnecting. A new request starts from a
reset state; send the message history each turn. No MTP, shared cache or
picker routing. Stop the adapter with Ctrl-C to release the worker.

The default 300-second generation deadline includes prefill. For long
prompts on a dedicated host, set `--request-timeout` explicitly (up to
5,400 seconds) and configure the client accordingly. Both the HTTP body
and the worker frame are limited to 2 MiB. A token count alone does not
guarantee that a request fits. The private qualification driver has its
own shorter, fixed deadline; the CLI option cannot extend a grant.

On the managed host use only the [isolated qualification path](research/qwen4/README.md#private-api-canary--public-225).
Passing that panel alone is not a production release.

## Use the separately managed server

OpenAI-compatible inference on **infer** (RTX 3090, 24 GiB VRAM, 64 GiB RAM). The picker serves one model at a time. **`glimmer-solo`** boots Muse Glimmer 1.5 30B Q4_K with a DFlash-2 draft and one 262,144-token slot.

1. Open the picker on [this host](http://127.0.0.1:8090/) or at `http://<your-tailnet-host>:8090/`, substituting your own host. Check the active preset before sending work.
2. Use the matching alias in your client. For OpenAI-compatible clients append `/v1` to the picker URL and configure the bearer in the client's credential store. Don't connect directly to the private backend on `:8080`.
3. Occasional subagents can queue on Solo. For two concurrent long histories select **`glimmer-duo`**; for four independent 128K slots use **`qwen4-coder`**. A switch reloads the worker and does not change the boot default.

```bash
# On the serving host: inspect the service without printing credentials.
~/dev/infer-deploy/bin/status

# On a client with the infer provider configured, while the default is active:
omp --model infer/glimmer-solo --thinking low
```

| Client alias | Picker preset | Slots × context | Use |
| --- | --- | --- | --- |
| `glimmer-solo` | `glimmer-30b-dflash-256k` | 1 × 256K | Default, DFlash-2 |
| `glimmer-duo` | `glimmer-30b-ngram-2x256k` | 2 × 256K | Concurrent sessions, n-gram 4/8 |
| `qwen4-256k` | `qwen4-strata-256k` | 1 × 256K | Strata, MTP draft |
| `qwen4-coder` | `qwen4-strata-4x128k` | 4 × 128K | Parallel agents |
| `qwen4-duo` | `qwen4-strata-2x128k` | 2 × 128K | Main session and one worker |
| `qwen4-solo` | `qwen4-strata` | 1 × 128K | Shorter single sessions |
| `qwen4-fallback` | `qwen4-35b-a3b` | 1 × 128K | llama.cpp |
| `qwen4-fallback-256k` | `qwen4-35b-a3b-256k` | 1 × 256K | llama.cpp |

## Work on the project

The links below describe the host-specific serving and research setup. Deployment is separately managed and is not included in this repository; editing this checkout does not update a running copy.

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
