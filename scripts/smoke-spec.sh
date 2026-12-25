#!/usr/bin/env bash
# Smoke for daily-spec (draft speculative) profile. Does not switch profiles.
# Expect CONTEXT_PROFILE=daily-spec (or SPEC_TYPE=draft-simple) already loaded.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${ENV_FILE:-${ROOT_DIR}/infer-server.env}"

if [[ -f "${ENV_FILE}" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

HOST_RAW="${HOST:-tailscale}"
PORT="${PORT:-8080}"
MODEL_ALIAS="${MODEL_ALIAS:-Qwen2.5-Coder-7B-Instruct}"
# shellcheck source=lib-bind-host.sh
source "${SCRIPT_DIR}/lib-bind-host.sh"
case "${LOOPBACK_FORWARD:-auto}" in
  0|off|false|no|OFF|FALSE|NO) HOST="$(resolve_bind_host "${HOST_RAW}")" ;;
  *) HOST="127.0.0.1" ;;
esac
BASE_URL="http://${HOST}:${PORT}"

profile="${CONTEXT_PROFILE:-}"
spec="${SPEC_TYPE:-}"
if [[ "${profile}" != "daily-spec" && "${spec}" != "draft-simple" ]]; then
  echo "WARN: CONTEXT_PROFILE=${profile:-unset} SPEC_TYPE=${spec:-unset} — expected daily-spec / draft-simple" >&2
fi

echo "Smoke-spec: POST ${BASE_URL}/v1/chat/completions (model=${MODEL_ALIAS})"

# Coding-shaped prompt (where draft speculation pays rent).
HTTP_CODE="$(curl -sS -o /tmp/infer-server-smoke-spec.json -w '%{http_code}' \
  -X POST "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer local' \
  -d "{
    \"model\": \"${MODEL_ALIAS}\",
    \"messages\": [
      {\"role\": \"user\", \"content\": \"Write a Python function add(a, b) that returns a+b. Reply with only the function.\"}
    ],
    \"max_tokens\": 64,
    \"temperature\": 0
  }")"
if [[ "${HTTP_CODE}" != "200" ]]; then
  echo "FAIL: HTTP ${HTTP_CODE}" >&2
  cat /tmp/infer-server-smoke-spec.json >&2 || true
  exit 1
fi

if ! grep -q '"content"' /tmp/infer-server-smoke-spec.json; then
  echo "FAIL: response missing content field" >&2
  cat /tmp/infer-server-smoke-spec.json >&2
  exit 1
fi

python3 - <<'PY'
import json
with open("/tmp/infer-server-smoke-spec.json") as f:
    data = json.load(f)
content = (data["choices"][0]["message"]["content"] or "")
t = data.get("timings") or {}
gen = t.get("predicted_per_second")
draft_n = t.get("draft_n", data.get("draft_n"))
draft_acc = t.get("draft_n_accepted", data.get("draft_n_accepted"))
print(f"content_sample={content[:120]!r}")
if gen is not None:
    print(f"gen_tok_s={gen}")
if draft_n is not None:
    print(f"draft_n={draft_n} draft_n_accepted={draft_acc}")
if "def " not in content and "add" not in content.lower():
    raise SystemExit("FAIL: response does not look like an add() function")
print("OK")
PY

echo "OK (HTTP ${HTTP_CODE})"
