#!/usr/bin/env bash
# Smoke: context-router model ids switch daily ↔ long-gpu ↔ long-ram and restore daily.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROUTER_URL="${ROUTER_URL:-http://127.0.0.1:8090}"
UPSTREAM_PROPS="${UPSTREAM_PROPS:-http://127.0.0.1:8080/props}"
SWITCH_SCRIPT="${SWITCH_SCRIPT:-${ROOT_DIR}/scripts/switch-context.sh}"

echo "=== smoke-context-router ==="
echo "Router: ${ROUTER_URL}"

if ! curl -sS -o /dev/null -w '%{http_code}' --max-time 3 "${ROUTER_URL}/v1/models" | grep -q '^200$'; then
  echo "FAIL: router not reachable at ${ROUTER_URL}/v1/models" >&2
  echo "Start with: systemctl --user start infer-context-router.service" >&2
  exit 1
fi

echo "Ensuring start profile: daily"
"${SWITCH_SCRIPT}" daily >/tmp/smoke-router-daily-start.log

n_ctx_of() {
  curl -sS --max-time 5 "${UPSTREAM_PROPS}" | python3 -c \
    'import json,sys; print(json.load(sys.stdin)["default_generation_settings"]["n_ctx"])'
}

profile_of() {
  "${SWITCH_SCRIPT}" status 2>/dev/null | grep -E '^CONTEXT_PROFILE=' | head -n1 | cut -d= -f2-
}

assert_near() {
  local got="$1" want="$2" label="$3"
  # Allow small drift; expect exact slot sizes from profiles.
  if [[ "${got}" != "${want}" ]]; then
    echo "FAIL: ${label}: n_ctx=${got} want=${want}" >&2
    exit 1
  fi
  echo "OK: ${label}: n_ctx=${got}"
}

post_model() {
  local model="$1"
  local t0 t1 elapsed code
  t0="$(date +%s)"
  code="$(curl -sS -o /tmp/smoke-router-chat.json -w '%{http_code}' --max-time 200 \
    -X POST "${ROUTER_URL}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -H 'Authorization: Bearer local' \
    -d "{
      \"model\": \"${model}\",
      \"messages\": [{\"role\": \"user\", \"content\": \"Reply with exactly: ok\"}],
      \"max_tokens\": 8,
      \"temperature\": 0
    }")"
  t1="$(date +%s)"
  elapsed=$((t1 - t0))
  if [[ "${code}" != "200" ]]; then
    echo "FAIL: POST model=${model} HTTP ${code} (${elapsed}s)" >&2
    cat /tmp/smoke-router-chat.json >&2 || true
    exit 1
  fi
  echo "OK: POST model=${model} HTTP 200 in ${elapsed}s"
  if [[ "${elapsed}" -ge 180 ]]; then
    echo "FAIL: switch+completion took ${elapsed}s (>=180s budget)" >&2
    exit 1
  fi
}

echo "--- /v1/models must list four ids ---"
curl -sS "${ROUTER_URL}/v1/models" | python3 -c '
import json, sys
ids = {m["id"] for m in json.load(sys.stdin)["data"]}
need = {"gpt-4o-mini", "gpt-4o-mini-spec", "gpt-4o-mini-long", "gpt-4o-mini-long-ram"}
missing = need - ids
if missing:
    print("FAIL: missing model ids:", sorted(missing), file=sys.stderr)
    sys.exit(1)
print("OK: models", sorted(ids))
'

echo "--- switch → daily-spec via gpt-4o-mini-spec ---"
post_model "gpt-4o-mini-spec"
assert_near "$(n_ctx_of)" "32768" "daily-spec"
[[ "$(profile_of)" == "daily-spec" ]] || { echo "FAIL: profile=$(profile_of) want=daily-spec" >&2; exit 1; }

echo "--- switch → long-gpu via gpt-4o-mini-long ---"
post_model "gpt-4o-mini-long"
assert_near "$(n_ctx_of)" "65536" "long-gpu"
[[ "$(profile_of)" == "long-gpu" ]] || { echo "FAIL: profile=$(profile_of) want=long-gpu" >&2; exit 1; }

echo "--- switch → long-ram via gpt-4o-mini-long-ram ---"
post_model "gpt-4o-mini-long-ram"
assert_near "$(n_ctx_of)" "131072" "long-ram"
[[ "$(profile_of)" == "long-ram" ]] || { echo "FAIL: profile=$(profile_of) want=long-ram" >&2; exit 1; }

echo "--- restore daily via gpt-4o-mini ---"
post_model "gpt-4o-mini"
assert_near "$(n_ctx_of)" "32768" "daily"
[[ "$(profile_of)" == "daily" ]] || { echo "FAIL: profile=$(profile_of) want=daily" >&2; exit 1; }

echo "=== smoke-context-router PASS (left on daily) ==="
