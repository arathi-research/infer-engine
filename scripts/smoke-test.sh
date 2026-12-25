#!/usr/bin/env bash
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

echo "Smoke test: POST ${BASE_URL}/v1/chat/completions (model=${MODEL_ALIAS})"
# Fast daily path only. For long-context / needle checks use scripts/smoke-context.sh.

HTTP_CODE="$(curl -sS -o /tmp/infer-server-smoke.json -w '%{http_code}' \
  -X POST "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer local' \
  -d "{
    \"model\": \"${MODEL_ALIAS}\",
    \"messages\": [
      {\"role\": \"user\", \"content\": \"Reply with exactly: ok\"}
    ],
    \"max_tokens\": 16,
    \"temperature\": 0
  }")"
if [[ "${HTTP_CODE}" != "200" ]]; then
  echo "FAIL: HTTP ${HTTP_CODE}" >&2
  cat /tmp/infer-server-smoke.json >&2 || true
  exit 1
fi

if ! grep -q '"content"' /tmp/infer-server-smoke.json; then
  echo "FAIL: response missing content field" >&2
  cat /tmp/infer-server-smoke.json >&2
  exit 1
fi

echo "OK (HTTP ${HTTP_CODE})"
cat /tmp/infer-server-smoke.json
echo
