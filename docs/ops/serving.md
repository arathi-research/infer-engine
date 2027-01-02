# Serving Glimmer and Qwen4

| Endpoint | Service | Use |
|---|---|---|
| `:8090` | [`infer-context-router.service`](../../systemd/infer-context-router.service) | Picker UI, status and OpenAI-compatible client API |
| `127.0.0.1:8080` | `picker-local.service` | Managed Strata or llama.cpp worker; never expose or use as a client endpoint |

The router binds `0.0.0.0`. Restrict access to trusted networks. The static UI
at `/` and `/ui` is public; status, chat and switch requests require
`Authorization: Bearer …`, not `x-api-key`. The same credential can switch the
shared worker. Keep it out of command arguments, logs and version control.

## Check the active preset

On the serving host, run this read-only request as the operator (Bash, curl and jq).
The header is passed on stdin so the key is not in the process arguments.

```bash
jq -er '"Authorization: Bearer " + (.api_key | select(type == "string" and length > 0))' \
  "$HOME/.config/strata/sglang-quality.json" |
  curl -fsS -H @- http://127.0.0.1:8090/status |
  jq -e '{engine, active_preset, active_alias, slots, n_ctx, busy, switching_to, switch_error}'
```

For the boot preset, expect `engine: "local"`, `active_preset: "glimmer-30b-dflash-256k"`,
`active_alias: "glimmer-solo"`, `slots: 1` and `n_ctx: 262144`. `busy` tracks
router switches, **not** active generations. The slot count is preset metadata,
not an idle check. Neither the persisted `.engine-state` nor `GET /v1/models`
proves a model is running.

## Send a request

With the [infer OMP provider](tailscale-omp.md) configured and the default active:

```bash
omp --model infer/glimmer-solo --thinking low -p 'Reply with pong only.'
```

Other clients use `http://127.0.0.1:8090/v1` as the local base URL. Send
`POST /v1/chat/completions` with `model: "glimmer-solo"` or its canonical ID.
The router forwards the canonical ID. An inactive or unavailable local preset
returns **503** `upstream_unavailable` without switching or replaying the
request. Check status and [switch explicitly](switching.md) only if needed.
