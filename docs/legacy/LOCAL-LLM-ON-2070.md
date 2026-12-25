# Local LLM on RTX 2070 — ops notes

Practical guidance from setup and day-to-day use on this host. For install, env, systemd, and client config, see [README.md](./README.md).

**Security:** Keep unauthenticated inference APIs and UIs bound to loopback. For remote access, use an SSH tunnel or an authenticated, access-controlled gateway; network exposure without authentication is unsafe.

## Hardware and baseline

| Resource | Spec |
|---|---|
| GPU | NVIDIA GeForce RTX 2070, 8 GB VRAM (Turing) |
| RAM | ~30 GB |
| CPU | Intel i7-6700 (4c / 8t) |

**Live measured** (Qwen2.5-Coder-7B-Instruct **Q5_K_M**, `CTX=32768`, `-ctk/-ctv q8_0`, full GPU offload, 2026-09-12):

| Metric | Value |
|---|---|
| Generation | ~43 tok/s (recent slots) |
| VRAM (idle with model) | ~6014 MiB |
| Context | 32768 |
| OOM at 32k | None observed on this host |

**Earlier Q4 @ 8k baseline** (same day, historical): ~69 tok/s gen, ~600 tok/s prompt eval, ~4886 MiB VRAM. Q4 GGUF remains on disk as fallback.

Stay fully on GPU when possible. The i7-6700 makes CPU/RAM offload painful. Prefer **Q5 + 32k** for daily coding; fall back to Q4 if VRAM is tight.

## Current stack

| Piece | Location / value |
|---|---|
| Engine | `llama-server` (llama.cpp, CUDA build) |
| Binary | `~/app/llama.cpp/build/bin/llama-server` |
| Models | `~/app/models/` |
| Ops repo | `~/app/infer-server` |
| Service | `systemctl --user` units `infer-qwen.service` + `infer-context-router.service` |
| Bind | Use loopback: llama `127.0.0.1:8080` and router `127.0.0.1:8090`; use an SSH tunnel for remote clients |
| Model ids | `:8090` Cursor catalog: `gpt-4o-mini` → daily; `gpt-4o-mini-spec` → daily-spec; `gpt-4o-mini-long` → long-gpu; `gpt-4o-mini-long-ram` → long-ram. `:8080` `/v1/models`: live GGUF name (`Qwen2.5-Coder-7B-Instruct`, …) |
| CUDA libs | `LD_LIBRARY_PATH=~/app/deps/usr/local/cuda-13.1/lib64` (required at runtime) |
| Live defaults | `NGL=999`, `CTX=32768`, `CTK/CTV=q8_0`, `KV_OFFLOAD=1`, `NP=1`, `THREADS=4`, `BATCH=512`, `UBATCH=256`, `FA=on`, `--jinja` |
| Live GGUF | `Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf` |
| Draft GGUF (opt-in) | `Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf` for `daily-spec` |

Config lives in `infer-server.env` (gitignored). Scripts: `run-llama-server.sh`, `switch-model.sh`, `switch-context.sh`, `context-router.py`, `smoke-test.sh`, `smoke-spec.sh`, `smoke-context.sh`, `smoke-context-router.sh`, `bench-context.sh`, `bench-spec.sh`.

## Models on disk

Several GGUFs may sit under `~/app/models/`; only one is loaded at a time. Prefer Q4_K_M on 8 GB except live Coder Q5.

| Alias | Preferred file | Notes |
|---|---|---|
| `code` | `Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf` | Live coding default |
| `office` | `Qwen2.5-7B-Instruct-Q4_K_M.gguf` | General / office |
| `llama` | `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf` | Native 128k; no YaRN ≤128k |
| `vl` | `Qwen_Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf` | Text OK; **no mmproj in archive** |
| `glm` | `glm-4-9b-chat-Q4_K_M.gguf` | Prefer Q4; daily CTX=16k |
| `bonsai-8` | `Bonsai-8B-Q1_0.gguf` | Fast tiny 1-bit; also `bonsai` |
| `tbonsai-8` | `Ternary-Bonsai-8B-Q2_0_g64.gguf` | Better tiny ternary |
| `bonsai-27` | `Bonsai-27B-Q1_0.gguf` + `mmproj-Q8_0` | Only 2070-fit intelligent VL (~4.8–5.8 GiB official peak) |
| `bonsai-4` / `bonsai-1.7` | `Bonsai-*-Q1_0.gguf` | Smaller 1-bit text |
| `tbonsai-4` / `tbonsai-1.7` | `Ternary-Bonsai-*-Q2_0_g64.gguf` | Smaller ternary text |
| Draft | `Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf` | `daily-spec` only (with Coder) |

```bash
./scripts/switch-model.sh list
./scripts/switch-model.sh status
./scripts/switch-model.sh code|office|llama|vl|glm|bonsai-8|tbonsai-8|bonsai-27
```

Switch rewrites `MODEL_PATH`, re-applies the current context profile for that family (clears Qwen YaRN/`daily-spec` when leaving Coder), and restarts `infer-qwen` (~10–30s).

## One model hot at a time

**Why:** each 7B weight set plus KV wants most of 8 GB VRAM; this card cannot hold Instruct and Coder both fully on GPU.

| Resource | Role |
|---|---|
| Disk | Keep Q5 + Q4 (+ office) GGUFs ready — cheap |
| VRAM | Run **one** fast model |
| RAM | Emergency layer offload only — slow on this CPU |

CI, git, builds, tests, editors, and mail clients run fine in parallel on CPU. They do not need a second model loaded. Dual models are for **role** (coding vs office), not a second concurrent brain.

## Switch vs Instruct→Coder “subagents”

**Switch** is the simple path: you pick the brain; one endpoint.

An orchestrator *can* route office → Instruct and code → Coder (Continue, Cline, custom script, etc.). On this card that still **serializes on the GPU**: unload → load → generate. It may look like subagents in the UI; under the hood it is still one hot model (or one fast + one crawling on CPU).

| Setup | Reality on 2070 |
|---|---|
| `switch-model.sh` | Cheap, explicit, one `/v1` |
| Dual endpoints + router | Possible UX; still serialize or slow-offload |
| 16 GB+ GPU | Both hot / instant handoff becomes realistic |

Prefer switch unless you are deliberately building a router that calls `switch-model` (or accepts CPU offload) for the subtask.

## Context (`CTX` daily; optional long profiles)

`./scripts/switch-context.sh` does not change `MODEL_PATH`; it picks family knobs from the loaded GGUF (`lib-model-profiles.sh`).

| Profile | Qwen Coder/office | VL (`qwen2vl`) | Llama 3.1 | GLM Q4 | Bonsai 1.7/4B | Bonsai 8 / T-8 | Bonsai-27B VL |
|---|---:|---:|---:|---:|---:|---:|---:|
| `daily` | 32768 | 32768 speed | 32768 speed | **16384** | 32768 | 32768 speed | **16384** + mmproj |
| `daily-spec` | 32768 + 0.5B (Coder only) | — | — | — | — | — | — |
| `long-gpu` | 65536 + YaRN×2 | 65536 native | 65536 native | 32768 tight | disabled | 65536 | 32768 tight |
| `long-ram` | 131072 + YaRN×4 + RAM KV | **128000** + RAM KV | **131072** + RAM KV | 65536 + RAM KV | disabled | 65536 + RAM KV | 65536 + RAM KV |

Coder/office train ctx is 32768 — long profiles **must** use `qwen2.context_length` + YaRN. VL (`qwen2vl.context_length=128000`), Llama (`131072`), and GLM (`131072`) already train ≥128k — **do not** apply `qwen2.*` overrides or CLI YaRN. Bonsai 1.7/4B long slots equal daily so options mark them unavailable. Details: [../ops/context-ladder.md](../ops/context-ladder.md), [../ops/speculative-gates.md](../ops/speculative-gates.md).

```bash
./scripts/switch-context.sh status
./scripts/switch-context.sh daily|daily-spec|long-gpu|long-ram
```

| Myth | Reality |
|---|---|
| Model only sees a couple of snippets | It sees up to the configured ctx of what the harness sends |
| Need the whole repo in context | No — retrieve relevant files/diffs/logs |
| Useless for CI/git | CI runs on CPU; send the failing log/diff |
| Bigger `-c` always means usable context | Not without YaRN + metadata override on this GGUF |

**Limiting for:** huge single files, giant pasted archives, “read the entire codebase.” Fix with smarter retrieval (search → open 2–3 files), not by loading a second model. Drop `CTX` only if VRAM OOMs; prefer Q5+32k daily when it fits.

**Good uses:** rewrite a function, fix from a test failure, draft a commit message, summarize a CI error, edit a few related modules at a time. Use `long-gpu` / `long-ram` when the prompt itself is tens of thousands of tokens.

## Cursor and harnesses

OpenAI-compatible base URL for Cursor: `http://127.0.0.1:8090/v1` on this host / Remote-SSH (API key any non-empty string). Direct llama is `http://127.0.0.1:8080/v1` for debug/UI. **Risk:** llama-server has no authentication by default; keep both endpoints on loopback and use an SSH tunnel or authenticated, access-controlled gateway for remote clients.

| Goal | Expectation |
|---|---|
| Cursor Chat / model picker → local | **Cursor Settings → Models**: key `local` (toggle on), Override Base URL `http://127.0.0.1:8090/v1`, **+ Add Model** `gpt-4o-mini` (daily), `gpt-4o-mini-spec` (daily-spec), `gpt-4o-mini-long` (long-gpu), `gpt-4o-mini-long-ram` (long-ram). Default picker: **`gpt-4o-mini`**. Profile change ≈10–30s restart, not hot-swap. |
| llama Web UI profile switcher | `http://127.0.0.1:8080/` (after `./scripts/patch-llama-ui.sh`) — bottom-right pill shows the real `--alias` (e.g. `Qwen2.5-Coder-7B-Instruct`); chevron switches Daily / Spec / Long GPU / Long RAM via `:8090` |
| Configure via `settings.json` | **No** — OpenAI key + override URL are UI / secure storage only (see [`cursor-local-llm.ui.json`](../../cursor-local-llm.ui.json)) |
| Cursor **Agent** becomes the local model | Unreliable — Agent is built around Cursor-hosted models; local 7B may struggle |
| Local model **writes** files | Use Continue / Cline / Aider (or similar) pointed at `/v1` |
| llama-server UI / raw curl | Chat only; you copy-paste |

With Cursor **Remote-SSH** to this host, use `127.0.0.1:8090` as above. From another machine, establish an SSH local port forward to the host's loopback port and use the local forwarded URL. For the current server, see [serving and authentication](../ops/serving.md).

## Model chooser (8 GB budget)

Keep a **~5–6 GB weight** budget so KV cache and useful context still fit. Chasing **6–7 GB weights** usually means tiny context or OOM — that is the danger band, not an upgrade.

| Option | Verdict |
|---|---|
| Qwen2.5-Coder-7B **Q5** + 32k (live) | Prefer for daily coding on this host |
| Qwen2.5-Coder-7B **Q4** (on disk) | Fallback / `switch-model.sh code`; Instruct-7B Q4 for office |
| Bonsai-8B **Q1_0** / Ternary-8B **g64** | Tiny switch profiles (`bonsai-8` / `tbonsai-8`) |
| Bonsai-27B **Q1_0** + **mmproj-Q8_0** | Only 2070-fit intelligent VL (`bonsai-27`). Official demo peak **4.8 GiB @ 4K / 5.2 GiB @ 10K** (text); +mmproj-Q8 ≈ **5.7–6.1 GiB**. This is the ~6 GB Bonsai that already runs. |
| Ternary-27B **Q2_g64** / Bonsai-2 **PTQ1_0** | **Not** on this switcher. Prism’s **5.9 GB** is ideal ternary size (HF card / docs lineup), not VRAM at context. `Q2_g64` is **7.59 GB weights**; official 4K peak for the smaller `Q2_0` is **7.8–8.4 GB** before mmproj. Bonsai-2 PTQ1_0 (~5.95 GB) needs the PrismML llama.cpp fork (this host has stock only). |
| Qwen3-8B Q4 | Optional experiment for office/reasoning; tighter VRAM; not needed by default; may not beat Coder for code |
| DeepSeek-R1-Distill-Qwen-7B Q4 | Same class if you want a “think harder” profile later |
| DeepSeek-Coder-6.7B-Instruct Q4 | Same class; overlaps Coder-7B role |
| DeepSeek-V3 / big R1 / full Coder-V2 | No on 8 GB |

Do not replace both Qwen2.5 models hoping for a free upgrade. Add another GGUF only if you want another switch profile.

## Quick commands

```bash
cd ~/app/infer-server

./scripts/switch-model.sh list
./scripts/switch-model.sh status
./scripts/switch-model.sh code|office|llama|vl|glm|bonsai-8|tbonsai-8|bonsai-27
./scripts/switch-context.sh status
./scripts/switch-context.sh daily|daily-spec|long-gpu|long-ram
./scripts/smoke-test.sh
./scripts/smoke-spec.sh
./scripts/smoke-context.sh
./scripts/smoke-context-router.sh

systemctl --user status infer-qwen.service infer-context-router.service
systemctl --user restart infer-qwen.service
systemctl --user stop infer-qwen.service
systemctl --user start infer-qwen.service
systemctl --user start infer-context-router.service

curl -sS http://127.0.0.1:8090/v1/models
curl -sS http://127.0.0.1:8080/v1/models
nvidia-smi
```

## See also

- [README.md](./README.md) — setup, env, systemd install, Continue example, API curls
- [../ops/context-ladder.md](../ops/context-ladder.md) — measured CTX × KV ladder and profile picks
