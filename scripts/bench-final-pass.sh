#!/usr/bin/env bash
# Final-pass measurements: CUDA graphs on/off, draft n_max/quant, cache-reuse TTFT.
# Stops infer-qwen for the duration; restores non-spec daily unless --no-restore.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${ENV_FILE:-${ROOT_DIR}/infer-server.env}"
UNIT="${UNIT:-infer-qwen.service}"
BENCH_PORT="${BENCH_PORT:-18080}"
BENCH_HOST="${BENCH_HOST:-127.0.0.1}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/.bench-logs/final-pass}"
OUT_TSV="${OUT_TSV:-${LOG_DIR}/results.tsv}"
PROMPT_TOKENS="${PROMPT_TOKENS:-2048}"
MAX_TOKENS="${MAX_TOKENS:-128}"
LOAD_TIMEOUT_S="${LOAD_TIMEOUT_S:-240}"
REQ_TIMEOUT_S="${REQ_TIMEOUT_S:-600}"
WARMUP_RUNS="${WARMUP_RUNS:-1}"
TIMED_RUNS="${TIMED_RUNS:-3}"
RESTORE=1

DRAFT_Q4="${DRAFT_Q4:-$HOME/app/models/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf}"
DRAFT_Q8="${DRAFT_Q8:-$HOME/app/models/Qwen2.5-Coder-0.5B-Instruct-Q8_0.gguf}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--no-restore]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-restore) RESTORE=0; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 1 ;;
  esac
done

set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

: "${MODEL_PATH:?}"
: "${LLAMA_SERVER_BIN:?}"
: "${LD_LIBRARY_PATH:?}"

MODEL_ALIAS="${MODEL_ALIAS:-gpt-4o-mini}"
NGL="${NGL:-999}"
THREADS="${THREADS:-4}"
BATCH="${BATCH:-512}"
UBATCH="${UBATCH:-256}"
FA="${FA:-on}"
NP="${NP:-1}"
CTX=32768
CTK=q8_0
CTV=q8_0

mkdir -p "${LOG_DIR}"
SERVER_PID=""

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  SERVER_PID=""
  # Do NOT unset GGML_CUDA_DISABLE_GRAPHS here — start_server calls cleanup
  # before every launch, and graphs-off cases need the env to survive.
}
trap cleanup EXIT

stop_unit() {
  if systemctl --user is-active --quiet "${UNIT}" 2>/dev/null; then
    echo "Stopping ${UNIT}…"
    systemctl --user stop "${UNIT}"
    sleep 2
  fi
}

restore_daily() {
  if [[ "${RESTORE}" != "1" ]]; then
    echo "Skipping restore (--no-restore)"
    return
  fi
  echo "Restoring non-spec daily…"
  "${ROOT_DIR}/scripts/switch-context.sh" daily || systemctl --user start "${UNIT}" || true
}

gpu_mem_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo "?"
}

wait_ready() {
  local i
  for i in $(seq 1 "${LOAD_TIMEOUT_S}"); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then return 1; fi
    if curl -sS -o /dev/null -w '%{http_code}' --max-time 2 \
      "http://${BENCH_HOST}:${BENCH_PORT}/v1/models" 2>/dev/null | grep -q '^200$'; then
      return 0
    fi
    sleep 1
  done
  return 1
}

make_code_prompt() {
  local target_tokens="$1"
  local chars=$((target_tokens * 4))
  local chunk=$'def compute_score(items):\n    total = 0\n    for item in items:\n        total += item.value\n    return total\n\n'
  local out=""
  while (( ${#out} < chars )); do out+="${chunk}"; done
  out="${out:0:${chars}}"
  printf 'Continue this Python module with a docstring and a unit test for compute_score. Keep style consistent.\n\n%s\n' "${out}"
}

# Shared long prefix + short unique suffix for cache-reuse TTFT.
make_prefix_prompt() {
  local shared_tokens="$1"
  local suffix="$2"
  local chars=$((shared_tokens * 4))
  local chunk="PREFIX_CACHE_LINE shared context for reuse measurement. "
  local out=""
  while (( ${#out} < chars )); do out+="${chunk}"; done
  out="${out:0:${chars}}"
  printf 'Read the shared context below, then answer the question in one short sentence.\n\nSHARED:\n%s\n\nQUESTION: %s\n' "${out}" "${suffix}"
}

parse_timings() {
  python3 - "$1" <<'PY'
import json, sys
path = sys.argv[1]
try:
    with open(path) as f:
        data = json.load(f)
except Exception as e:
    print(f"parse_error|{e}|||||||")
    raise SystemExit(0)
t = data.get("timings") or {}
print("|".join([
    "ok",
    str(t.get("prompt_n", "")),
    str(t.get("prompt_per_second", "")),
    str(t.get("predicted_n", "")),
    str(t.get("predicted_per_second", "")),
    f"{float(t['prompt_ms']):.1f}" if t.get("prompt_ms") is not None else "",
    str(t.get("draft_n", data.get("draft_n", ""))),
    str(t.get("draft_n_accepted", data.get("draft_n_accepted", ""))),
]))
PY
}

median_f() {
  python3 -c '
import sys
vals=sorted(float(x) for x in sys.argv[1:] if x not in ("","—","?"))
if not vals: print("—")
elif len(vals)%2: print(f"{vals[len(vals)//2]:.3f}")
else: print(f"{(vals[len(vals)//2-1]+vals[len(vals)//2])/2:.3f}")
' "$@"
}

ensure_gpu_free() {
  local used
  used="$(gpu_mem_used)"
  if [[ "${used}" =~ ^[0-9]+$ ]] && (( used > 500 )); then
    echo "WARNING: GPU ${used} MiB; cleaning leftovers…" >&2
    pkill -f "${LLAMA_SERVER_BIN}" 2>/dev/null || true
    sleep 2
  fi
}

# start_server NAME [extra llama-server args...]
# Honours GGML_CUDA_DISABLE_GRAPHS in the environment when set.
start_server() {
  local name="$1"
  shift
  CURRENT_LOG="${LOG_DIR}/${name}.log"
  cleanup
  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${BENCH_PORT}/tcp" 2>/dev/null || true
  fi
  pkill -f "${LLAMA_SERVER_BIN}.*--port ${BENCH_PORT}" 2>/dev/null || true
  sleep 1
  : >"${CURRENT_LOG}"
  (
    export LD_LIBRARY_PATH
    # Explicitly forward graphs toggle (inherited env is easy to clobber).
    if [[ -n "${GGML_CUDA_DISABLE_GRAPHS:-}" ]]; then
      export GGML_CUDA_DISABLE_GRAPHS
    else
      unset GGML_CUDA_DISABLE_GRAPHS || true
    fi
    exec "${LLAMA_SERVER_BIN}" \
      -m "${MODEL_PATH}" \
      -a "${MODEL_ALIAS}" \
      -ngl "${NGL}" \
      -c "${CTX}" \
      -ctk "${CTK}" \
      -ctv "${CTV}" \
      --kv-offload \
      "$@" \
      -np "${NP}" \
      -t "${THREADS}" \
      -b "${BATCH}" \
      -ub "${UBATCH}" \
      -fa "${FA}" \
      --jinja \
      --host "${BENCH_HOST}" \
      --port "${BENCH_PORT}"
  ) >>"${CURRENT_LOG}" 2>&1 &
  SERVER_PID=$!
}

run_smoke() {
  local resp="${LOG_DIR}/smoke-${1}.json"
  local http
  http="$(curl -sS -o "${resp}" -w '%{http_code}' --max-time 60 \
    -X POST "http://${BENCH_HOST}:${BENCH_PORT}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -H 'Authorization: Bearer local' \
    -d "{\"model\":\"${MODEL_ALIAS}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with exactly: ok\"}],\"max_tokens\":16,\"temperature\":0}" || true)"
  if [[ "${http}" != "200" ]]; then echo "FAIL|HTTP${http}"; return; fi
  if grep -qi '"content"[[:space:]]*:[[:space:]]*"[^"]*ok' "${resp}"; then echo "PASS|ok"
  else echo "WEAK|?"; fi
}

# Gen-speed case on code prompt.
run_gen_case() {
  local name="$1"
  shift
  ensure_gpu_free
  start_server "${name}" "$@"
  local log="${CURRENT_LOG}"
  local load_ok="fail" vram="?" smoke="—" notes=""
  local gen_samples=() prompt_samples=() draft_n_tot="" draft_n_acc=""

  if wait_ready; then
    load_ok="ok"
    sleep 1
    vram="$(gpu_mem_used)"
    smoke="$(run_smoke "${name}")"
    # Confirm graph status from log if possible.
    if grep -q 'disabling CUDA graphs due to GPU architecture' "${log}"; then
      notes+=" graphs=arch-disabled"
    elif grep -q 'CUDA graph warmup complete' "${log}"; then
      notes+=" graphs=warmup-seen"
    fi
    if [[ -n "${GGML_CUDA_DISABLE_GRAPHS:-}" ]]; then
      notes+=" env=DISABLE_GRAPHS"
    else
      notes+=" env=graphs-default"
    fi

    local prompt payload i resp parsed
    prompt="$(make_code_prompt "${PROMPT_TOKENS}")"
    payload="$(printf '%s' "${prompt}" | python3 -c '
import json,sys
model,max_tokens=sys.argv[1],int(sys.argv[2])
print(json.dumps({"model":model,"messages":[{"role":"user","content":sys.stdin.read()}],"max_tokens":max_tokens,"temperature":0}))
' "${MODEL_ALIAS}" "${MAX_TOKENS}")"

    for i in $(seq 1 $((WARMUP_RUNS + TIMED_RUNS))); do
      resp="${LOG_DIR}/${name}-run${i}.json"
      local http
      http="$(curl -sS -o "${resp}" -w '%{http_code}' --max-time "${REQ_TIMEOUT_S}" \
        -X POST "http://${BENCH_HOST}:${BENCH_PORT}/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -H 'Authorization: Bearer local' \
        -d "${payload}" || true)"
      if [[ "${http}" != "200" ]]; then
        notes+=" run${i}=HTTP${http}"
        continue
      fi
      (( i <= WARMUP_RUNS )) && continue
      parsed="$(parse_timings "${resp}")"
      IFS='|' read -r _st prompt_n prompt_tps gen_n gen_tps ttft draft_n draft_acc <<<"${parsed}"
      prompt_samples+=("${prompt_tps}")
      gen_samples+=("${gen_tps}")
      [[ -n "${draft_n}" ]] && draft_n_tot="${draft_n}" && draft_n_acc="${draft_acc}"
      notes+=" run${i}=${gen_tps}"
    done
  else
    notes="not ready"
    vram="$(gpu_mem_used)"
    tail -n 40 "${log}" >"${LOG_DIR}/${name}-tail.txt" || true
  fi

  local gen_med prompt_med
  gen_med="$(median_f "${gen_samples[@]:-}")"
  prompt_med="$(median_f "${prompt_samples[@]:-}")"
  printf '%s\n' "gen|${name}|${load_ok}|${vram}|${prompt_med}|${gen_med}|${draft_n_tot}|${draft_n_acc}|${smoke}|${notes}" >>"${OUT_TSV}"
  echo "  [gen/${name}] load=${load_ok} VRAM=${vram} gen_med=${gen_med} smoke=${smoke}"
  echo "  notes: ${notes}"
  cleanup
  sleep 2
}

# Cache-reuse TTFT: cold then warm with same shared prefix, different suffix.
run_cache_case() {
  local name="$1"
  local reuse_n="$2"
  shift 2
  ensure_gpu_free
  local extra=()
  if [[ "${reuse_n}" != "0" ]]; then
    extra+=(--cache-reuse "${reuse_n}")
  fi
  start_server "${name}" "${extra[@]}" "$@"
  local log="${CURRENT_LOG}"
  local load_ok="fail" vram="?" notes=""
  local cold_samples=() warm_samples=()

  if wait_ready; then
    load_ok="ok"
    sleep 1
    vram="$(gpu_mem_used)"
    notes+=" cache_reuse=${reuse_n}"

    local i resp parsed http
    # Identical shared prefix across cold/warm; only the question suffix differs.
    local shared_body
    shared_body="$(python3 -c '
chars=1536*4
chunk="PREFIX_CACHE_LINE shared context for reuse measurement. "
out=""
while len(out)<chars:
    out+=chunk
out=out[:chars]
print("Read the shared context below, then answer the question in one short sentence.\n\nSHARED:\n"+out+"\n\nQUESTION: ")
')"
    for i in $(seq 1 $((WARMUP_RUNS + TIMED_RUNS))); do
      local tag="pair${i}-$(date +%s%N)"
      local cold_payload warm_payload flush
      # Flush prior KV with a unique tiny request so cold is not warm from previous pair.
      flush="$(python3 -c '
import json,sys
print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":"flush "+sys.argv[2]}],"max_tokens":4,"temperature":0}))
' "${MODEL_ALIAS}" "${tag}")"
      curl -sS -o /dev/null --max-time 60 \
        -X POST "http://${BENCH_HOST}:${BENCH_PORT}/v1/chat/completions" \
        -H 'Content-Type: application/json' -H 'Authorization: Bearer local' \
        -d "${flush}" >/dev/null || true

      cold_payload="$(python3 -c '
import json,sys
print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":sys.argv[2]+sys.argv[3]}],"max_tokens":16,"temperature":0}))
' "${MODEL_ALIAS}" "${shared_body}" "What is 2+2? Reply with one number. (${tag})")"
      warm_payload="$(python3 -c '
import json,sys
print(json.dumps({"model":sys.argv[1],"messages":[{"role":"user","content":sys.argv[2]+sys.argv[3]}],"max_tokens":16,"temperature":0}))
' "${MODEL_ALIAS}" "${shared_body}" "What is 3+3? Reply with one number. (${tag})")"

      resp="${LOG_DIR}/${name}-cold${i}.json"
      http="$(curl -sS -o "${resp}" -w '%{http_code}' --max-time "${REQ_TIMEOUT_S}" \
        -X POST "http://${BENCH_HOST}:${BENCH_PORT}/v1/chat/completions" \
        -H 'Content-Type: application/json' -H 'Authorization: Bearer local' \
        -d "${cold_payload}" || true)"
      if [[ "${http}" != "200" ]]; then notes+=" cold${i}=HTTP${http}"; continue; fi
      parsed="$(parse_timings "${resp}")"
      IFS='|' read -r _st _pn _ptps _gn _gtps cold_ttft _dn _da <<<"${parsed}"

      resp="${LOG_DIR}/${name}-warm${i}.json"
      http="$(curl -sS -o "${resp}" -w '%{http_code}' --max-time "${REQ_TIMEOUT_S}" \
        -X POST "http://${BENCH_HOST}:${BENCH_PORT}/v1/chat/completions" \
        -H 'Content-Type: application/json' -H 'Authorization: Bearer local' \
        -d "${warm_payload}" || true)"
      if [[ "${http}" != "200" ]]; then notes+=" warm${i}=HTTP${http}"; continue; fi
      parsed="$(parse_timings "${resp}")"
      IFS='|' read -r _st _pn _ptps _gn _gtps warm_ttft _dn _da <<<"${parsed}"

      (( i <= WARMUP_RUNS )) && continue
      cold_samples+=("${cold_ttft}")
      warm_samples+=("${warm_ttft}")
      notes+=" pair${i}=${cold_ttft}->${warm_ttft}"
    done
  else
    notes="not ready"
    vram="$(gpu_mem_used)"
  fi

  local cold_med warm_med
  cold_med="$(median_f "${cold_samples[@]:-}")"
  warm_med="$(median_f "${warm_samples[@]:-}")"
  printf '%s\n' "cache|${name}|${load_ok}|${vram}|${cold_med}|${warm_med}|${reuse_n}|||${notes}" >>"${OUT_TSV}"
  echo "  [cache/${name}] load=${load_ok} VRAM=${vram} cold_TTFT_med=${cold_med} warm_TTFT_med=${warm_med}"
  echo "  notes: ${notes}"
  cleanup
  sleep 2
}

# --- main ---
: >"${OUT_TSV}"
stop_unit

echo "=== 1) Baseline daily (CUDA graphs default ON) ==="
unset GGML_CUDA_DISABLE_GRAPHS || true
run_gen_case "daily-graphs-on"

echo "=== 2) Daily with CUDA graphs forced OFF ==="
export GGML_CUDA_DISABLE_GRAPHS=1
run_gen_case "daily-graphs-off"
unset GGML_CUDA_DISABLE_GRAPHS

echo "=== 3) daily-spec current (Q4 n_max=8) + graphs ON ==="
run_gen_case "spec-q4-n8" \
  --spec-type draft-simple \
  --spec-draft-model "${DRAFT_Q4}" \
  --spec-draft-n-max 8 \
  --spec-draft-ngl 999

echo "=== 4) daily-spec graphs OFF ==="
export GGML_CUDA_DISABLE_GRAPHS=1
run_gen_case "spec-q4-n8-graphs-off" \
  --spec-type draft-simple \
  --spec-draft-model "${DRAFT_Q4}" \
  --spec-draft-n-max 8 \
  --spec-draft-ngl 999
unset GGML_CUDA_DISABLE_GRAPHS

echo "=== 5) Draft tuning: Q4 n_max=12 ==="
run_gen_case "spec-q4-n12" \
  --spec-type draft-simple \
  --spec-draft-model "${DRAFT_Q4}" \
  --spec-draft-n-max 12 \
  --spec-draft-ngl 999

echo "=== 6) Draft tuning: Q4 n_max=16 ==="
run_gen_case "spec-q4-n16" \
  --spec-type draft-simple \
  --spec-draft-model "${DRAFT_Q4}" \
  --spec-draft-n-max 16 \
  --spec-draft-ngl 999

if [[ -f "${DRAFT_Q8}" ]]; then
  echo "=== 7) Draft tuning: Q8 n_max=8 ==="
  run_gen_case "spec-q8-n8" \
    --spec-type draft-simple \
    --spec-draft-model "${DRAFT_Q8}" \
    --spec-draft-n-max 8 \
    --spec-draft-ngl 999
else
  echo "SKIP Q8 draft — missing ${DRAFT_Q8}"
fi

echo "=== 8) Cache reuse TTFT (0 vs 256) ==="
run_cache_case "cache-reuse-0" 0
run_cache_case "cache-reuse-256" 256

echo
echo "Results TSV: ${OUT_TSV}"
column -t -s'|' "${OUT_TSV}" 2>/dev/null || cat "${OUT_TSV}"

restore_daily
echo "Done."
