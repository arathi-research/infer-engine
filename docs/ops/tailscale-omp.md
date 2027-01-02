# Use Glimmer and Qwen4 from OMP

Use the picker on **`:8090`**. For remote use, prefer Tailscale: the API uses
HTTP, and the bearer also authorizes changes to the shared worker. Never expose
the picker to the public internet or forward the loopback backend on `:8080`.

| Client location | OpenAI-compatible base URL |
|---|---|
| Tailscale peer | `http://<your-tailnet-host>:8090/v1` |
| Trusted LAN | `http://<your-lan-host>:8090/v1` |
| the serving host itself | `http://127.0.0.1:8090/v1` |

## Remote client

Configure a provider named `infer` in `~/.omp/agent/models.yml`, or substitute your own provider name in the commands below. For a remote copy,
set `baseUrl` to the appropriate URL above and `apiKey` to the environment
variable name `INFER_PICKER_API_KEY`, not the secret. Include the
[model alias](../qualified/presets.md) you intend to use. For the default,
the model ID is `glimmer-solo` and its context window is `262144`.
`glimmer-duo` has the same **per-session** limit. For both aliases, use
`api: openai-completions`, text input, `reasoning: true`, and these model
compatibility settings instead of the Qwen chat template:

```yaml
compat:
  supportsDeveloperRole: false
  supportsStore: false
  supportsReasoningEffort: true
  maxTokensField: max_tokens
  thinkingFormat: openai
```

In Bash, with tracing off, enter the bearer privately. Check the active
selection before starting a session (change `base` for LAN or local use).

```bash
base='http://<your-tailnet-host>:8090'  # Replace with your own host.
read -rsp 'Picker bearer: ' INFER_PICKER_API_KEY; printf '\n'
export INFER_PICKER_API_KEY
printf 'Authorization: Bearer %s\n' "$INFER_PICKER_API_KEY" |
  curl -fsS -H @- "$base/status" |
  jq -e '{engine, active_preset, active_alias, slots, n_ctx, busy, switch_error}'
```

If `active_alias` is `glimmer-solo` and no switch is in progress:

```bash
omp --model infer/glimmer-solo --thinking low
```

Use `--thinking low` for the measured Glimmer coding profile. Qwen4's
template settings are specific to Qwen4. Unset `INFER_PICKER_API_KEY` after
the session.

If the worker is on another preset, use its alias or arrange a
[guarded switch](switching.md) on the serving host. `qwen4-coder` needs the optional
four-slot preset; requesting it against the default returns **503**.
