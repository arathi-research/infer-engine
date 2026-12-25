# Autoresearch baseline (frozen)

Locked for Goal A of the autoresearch loop. Do not re-litigate these numbers while iterating candidates; re-measure only via the replay command below.

## Gate

| Metric | Baseline | SUCCESS |
|---|---|---|
| Profile | `long-ram` (`CTX=131072`, `CTK/CTV=q8_0`, `KV_OFFLOAD=0`, YaRN×4) | same profile identity |
| Needle | ~41610-token haystack, secret `NEBULA-7749` | must **PASS** |
| Gen tok/s | **5.6** | **≥ 6.72** (+20%) |
| Prompt tok/s | ~730 (informational) | no hard gate |
| Stretch | — | gen ≥ 10 tok/s + needle PASS (does not stop early alone) |

## Frozen long-ram defaults (known-good)

From `docs/context-ladder.md` needle row + live `infer-server.env` globals at lock time:

| Knob | Value |
|---|---|
| `CONTEXT_PROFILE` | `long-ram` |
| `CTX` | `131072` |
| `CTK` / `CTV` | `q8_0` / `q8_0` |
| `KV_OFFLOAD` | `0` |
| `ROPE_SCALING` / `ROPE_SCALE` / `YARN_ORIG_CTX` | `yarn` / `4` / `32768` |
| `OVERRIDE_KV` | `qwen2.context_length=int:131072` |
| `NGL` | `999` |
| `THREADS` | `4` |
| `BATCH` / `UBATCH` | `512` / `256` |
| `FA` | `on` |
| Model | `Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf` |
| llama.cpp pin (at lock) | `3057bb66` (`b10931`) |

## Replay (reproduce baseline measurement)

```bash
cd ~/app/infer-server
./scripts/autoresearch-long-ram.sh replay-baseline
# → switch long-ram, needle --tokens 41610, print timings, restore daily
```

Needle harness: `scripts/smoke-context.sh --tokens 41610` (must PASS with gen ≈5.6 tok/s on this host).

## Budget

- Max **8** completed experiment iterations
- Or **72** wall-clock hours from loop start
- Whichever comes first → `OUTCOME=NO_IMPROVEMENT` in `docs/autoresearch-result.md`
- Always restore **`daily`** when the loop stops (unless user explicitly asks to stay on long-ram)
