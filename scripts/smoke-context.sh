#!/usr/bin/env bash
# Long-context sanity + needle-in-haystack check for the *currently running* server.
# Keep scripts/smoke-test.sh for the fast daily path.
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
CTX="${CTX:-32768}"
NEEDLE_PROMPT_TOKENS="${NEEDLE_PROMPT_TOKENS:-}"
MAX_TOKENS="${MAX_TOKENS:-32}"
REQ_TIMEOUT_S="${REQ_TIMEOUT_S:-900}"
SECRET_CODE="${SECRET_CODE:-NEBULA-7749}"

if [[ -z "${NEEDLE_PROMPT_TOKENS}" ]]; then
  # Target real tokens via /tokenize calibration inside the builder.
  # Daily stays ≤8k so this script remains optional-but-reasonable.
  if [[ "${CONTEXT_PROFILE:-daily}" == "daily" ]]; then
    NEEDLE_PROMPT_TOKENS=8192
  else
    NEEDLE_PROMPT_TOKENS=$((CTX * 60 / 100))
    if ((NEEDLE_PROMPT_TOKENS > 48000)); then
      NEEDLE_PROMPT_TOKENS=48000
    fi
    if ((NEEDLE_PROMPT_TOKENS < 16384)); then
      NEEDLE_PROMPT_TOKENS=16384
    fi
  fi
fi

usage() {
  cat <<EOF
Usage: $(basename "$0") [--tokens N]

Needle-in-haystack against the running llama-server at ${BASE_URL}.
Builds numbered unique records, places SECRET_CODE early, asks at the end.
Uses /tokenize to hit ~N real tokens. Payloads go through temp files.

  --tokens N   Target prompt token count (default from CTX / profile)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --tokens) NEEDLE_PROMPT_TOKENS="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 1 ;;
  esac
done

echo "Context smoke: profile=${CONTEXT_PROFILE:-?} CTX=${CTX} KV_OFFLOAD=${KV_OFFLOAD:-?} target≈${NEEDLE_PROMPT_TOKENS} tokens"
echo "POST ${BASE_URL}/v1/chat/completions (model=${MODEL_ALIAS})"

PROMPT_FILE="$(mktemp)"
PAYLOAD_FILE="$(mktemp)"
RESP="/tmp/infer-server-smoke-context.json"
cleanup() { rm -f "${PROMPT_FILE}" "${PAYLOAD_FILE}"; }
trap cleanup EXIT

python3 - "${BASE_URL}" "${NEEDLE_PROMPT_TOKENS}" "${SECRET_CODE}" "${PROMPT_FILE}" <<'PY'
import json, sys, urllib.request

base, target, secret, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]

def n_tokens(text: str) -> int:
    req = urllib.request.Request(
        f"{base}/tokenize",
        data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        return len(json.load(r)["tokens"])

def build(nlines: int) -> str:
    lines = [f"Record {i}: value={i * 7 % 9973} note=item-{i}." for i in range(nlines)]
    lines[max(5, nlines // 15)] = f"Record NEEDLE: IMPORTANT FACT: The secret code is {secret}."
    return "\n".join(lines) + "\nQuestion: What is the secret code from the IMPORTANT FACT? Reply with only the code."

# ~20 tokens/line observed for this pattern; binary-search line count.
lo, hi = max(50, target // 40), max(200, target // 10)
best = build(lo)
best_n = n_tokens(best)
for _ in range(12):
    mid = (lo + hi) // 2
    cand = build(mid)
    n = n_tokens(cand)
    print(f"calibrate lines={mid} tokens={n} (target={target})", flush=True)
    best, best_n = cand, n
    if n < target:
        lo = mid + 1
    else:
        hi = mid
    if abs(n - target) < max(64, target // 50):
        break

# Keep a little headroom under configured CTX if known via env-ish default.
with open(out, "w", encoding="utf-8") as f:
    f.write(best)
print(f"using tokens≈{best_n}", flush=True)
PY

python3 - "${MODEL_ALIAS}" "${MAX_TOKENS}" "${PROMPT_FILE}" "${PAYLOAD_FILE}" <<'PY'
import json, sys
model, max_tokens, prompt_path, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
with open(prompt_path, encoding="utf-8") as f:
    prompt = f.read()
with open(out_path, "w", encoding="utf-8") as f:
    json.dump({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }, f)
PY

HTTP_CODE="$(curl -sS -o "${RESP}" -w '%{http_code}' --max-time "${REQ_TIMEOUT_S}" \
  -X POST "${BASE_URL}/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer local' \
  --data-binary @"${PAYLOAD_FILE}")"

if [[ "${HTTP_CODE}" != "200" ]]; then
  echo "FAIL: HTTP ${HTTP_CODE}" >&2
  cat "${RESP}" >&2 || true
  exit 1
fi

CONTENT="$(python3 - "${RESP}" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    data = json.load(f)
print(data["choices"][0]["message"]["content"])
PY
)"

echo "Reply: ${CONTENT}"

if grep -Fq "${SECRET_CODE}" <<<"${CONTENT}"; then
  echo "OK: needle found (${SECRET_CODE})"
  python3 - "${RESP}" <<'PY' || true
import json, sys
with open(sys.argv[1]) as f:
    t = json.load(f).get("timings") or {}
if t:
    print(f"timings: prompt_n={t.get('prompt_n')} prompt_tok/s={t.get('prompt_per_second')} gen_tok/s={t.get('predicted_per_second')}")
PY
  exit 0
fi

echo "FAIL: reply did not contain needle ${SECRET_CODE}" >&2
cat "${RESP}" >&2
exit 1
