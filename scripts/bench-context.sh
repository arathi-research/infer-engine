#!/usr/bin/env bash
# Measure CTX × KV-quant × KV residency ladder for the live Q5 GGUF.
# Stops infer-qwen for the duration; restores daily profile when finished
# unless --no-restore is passed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${ENV_FILE:-${ROOT_DIR}/infer-server.env}"
UNIT="${UNIT:-infer-qwen.service}"
BENCH_PORT="${BENCH_PORT:-18080}"
BENCH_HOST="${BENCH_HOST:-127.0.0.1}"
OUT_MD="${OUT_MD:-${ROOT_DIR}/docs/ops/context-ladder.md}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/.bench-logs}"
PROMPT_TOKENS="${PROMPT_TOKENS:-2048}"
MAX_TOKENS="${MAX_TOKENS:-64}"
LOAD_TIMEOUT_S="${LOAD_TIMEOUT_S:-180}"
REQ_TIMEOUT_S="${REQ_TIMEOUT_S:-600}"
RESTORE=1

usage() {
  cat <<EOF
Usage: $(basename "$0") [--no-restore] [--port N] [--out PATH]

Sweeps context presets against the MODEL_PATH in infer-server.env.
Stops ${UNIT}, runs a temporary llama-server on ${BENCH_HOST}:${BENCH_PORT},
writes ${OUT_MD}, then restores daily and restarts the unit (unless --no-restore).
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-restore) RESTORE=0; shift ;;
    --port) BENCH_PORT="$2"; shift 2 ;;
    --out) OUT_MD="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Missing env file: ${ENV_FILE}" >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

: "${MODEL_PATH:?MODEL_PATH required}"
: "${LLAMA_SERVER_BIN:?LLAMA_SERVER_BIN required}"
: "${LD_LIBRARY_PATH:?LD_LIBRARY_PATH required for CUDA llama-server}"

MODEL_ALIAS="${MODEL_ALIAS:-gpt-4o-mini}"
NGL="${NGL:-999}"
THREADS="${THREADS:-4}"
BATCH="${BATCH:-512}"
UBATCH="${UBATCH:-256}"
FA="${FA:-on}"
NP="${NP:-1}"

mkdir -p "${LOG_DIR}" "$(dirname "${OUT_MD}")"

# name|CTX|CTK|CTV|KV_OFFLOAD(1=GPU,0=RAM)
PRESETS=(
  "daily|32768|q8_0|q8_0|1"
  "vram-64k-q8|65536|q8_0|q8_0|1"
  "vram-64k-q4|65536|q4_0|q4_0|1"
  "vram-96k-q4|98304|q4_0|q4_0|1"
  "vram-128k-q4|131072|q4_0|q4_0|1"
  "ram-128k-q8|131072|q8_0|q8_0|0"
  "ram-256k-q4|262144|q4_0|q4_0|0"
)

SERVER_PID=""
STOPPED_UNIT=0

cleanup() {
  if [[ -n "${SERVER_PID}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  SERVER_PID=""
}
trap cleanup EXIT

stop_unit() {
  if systemctl --user is-active --quiet "${UNIT}" 2>/dev/null; then
    echo "Stopping ${UNIT} for bench…"
    systemctl --user stop "${UNIT}"
    STOPPED_UNIT=1
    sleep 2
  fi
}

restore_daily() {
  if [[ "${RESTORE}" != "1" ]]; then
    echo "Skipping restore (--no-restore)"
    return
  fi
  echo "Restoring daily profile and restarting ${UNIT}…"
  CONTEXT_PROFILE=daily \
  CTX=32768 CTK=q8_0 CTV=q8_0 KV_OFFLOAD=1 \
  "${ROOT_DIR}/scripts/switch-context.sh" daily || {
    # Fallback if switch script fails mid-edit
    systemctl --user start "${UNIT}" || true
  }
}

gpu_mem_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo "?"
}

rss_kib() {
  local pid="$1"
  if [[ -r "/proc/${pid}/status" ]]; then
    awk '/VmRSS:/ {print $2}' "/proc/${pid}/status"
  else
    echo "?"
  fi
}

wait_ready() {
  local base="http://${BENCH_HOST}:${BENCH_PORT}"
  local i
  for i in $(seq 1 "${LOAD_TIMEOUT_S}"); do
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      return 1
    fi
    if curl -sS -o /dev/null -w '%{http_code}' --max-time 2 "${base}/v1/models" 2>/dev/null | grep -q '^200$'; then
      return 0
    fi
    sleep 1
  done
  return 1
}

# Build a ~N-token prompt via repeated filler (≈1 token / 4 chars English-ish).
make_prompt() {
  local target_tokens="$1"
  local needle="${2:-}"
  local chars=$((target_tokens * 4))
  local chunk="The quick brown fox jumps over the lazy dog. Context filler line for ladder bench. "
  local out=""
  while (( ${#out} < chars )); do
    out+="${chunk}"
  done
  out="${out:0:${chars}}"
  if [[ -n "${needle}" ]]; then
    printf '%s\n\nIMPORTANT FACT: %s\n\n%s\n\nQuestion: What is the secret code mentioned in the IMPORTANT FACT? Reply with only the code.\n' \
      "${out:0:$((chars / 10))}" "${needle}" "${out:$((chars / 10))}"
  else
    printf 'Summarize the following padding in one short sentence, then say DONE.\n\n%s\n' "${out}"
  fi
}

json_escape() {
  python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'
}

parse_timings() {
  local json_file="$1"
  python3 - "$json_file" <<'PY'
import json, sys
path = sys.argv[1]
try:
    with open(path) as f:
        data = json.load(f)
except Exception as e:
    print(f"parse_error|{e}||||")
    sys.exit(0)
t = data.get("timings") or {}
prompt_n = t.get("prompt_n", "")
prompt_tps = t.get("prompt_per_second", "")
gen_n = t.get("predicted_n", "")
gen_tps = t.get("predicted_per_second", "")
prompt_ms = t.get("prompt_ms", "")
ttft = ""
if prompt_ms != "":
    ttft = f"{float(prompt_ms):.1f}"
content = ""
try:
    content = data["choices"][0]["message"]["content"]
except Exception:
    pass
content = (content or "").replace("\n", " ").strip()[:80]
print(f"ok|{prompt_n}|{prompt_tps}|{gen_n}|{gen_tps}|{ttft}|{content}")
PY
}

run_preset() {
  local name="$1" ctx="$2" ctk="$3" ctv="$4" kvo="$5"
  local log="${LOG_DIR}/${name}.log"
  local resp="${LOG_DIR}/${name}-resp.json"
  local kv_flag=("--kv-offload")
  local kv_label="GPU"
  if [[ "${kvo}" == "0" ]]; then
    kv_flag=(--no-kv-offload)
    kv_label="RAM"
  fi

  # Qwen2.5 train ctx is 32768; without YaRN + metadata override, llama-server
  # caps n_ctx_slot to train length even when -c is larger.
  local train_ctx=32768
  local extra_args=()
  if (( ctx > train_ctx )); then
    local scale
    scale="$(python3 -c "print(${ctx} / ${train_ctx})")"
    extra_args+=(--rope-scaling yarn)
    extra_args+=(--rope-scale "${scale}")
    extra_args+=(--yarn-orig-ctx "${train_ctx}")
    extra_args+=(--override-kv "qwen2.context_length=int:${ctx}")
  fi

  echo
  echo "=== preset ${name}: CTX=${ctx} CTK/CTV=${ctk}/${ctv} KV=${kv_label} ==="

  cleanup
  : >"${log}"

  (
    export LD_LIBRARY_PATH
    exec "${LLAMA_SERVER_BIN}" \
      -m "${MODEL_PATH}" \
      -a "${MODEL_ALIAS}" \
      -ngl "${NGL}" \
      -c "${ctx}" \
      -ctk "${ctk}" \
      -ctv "${ctv}" \
      "${kv_flag[@]}" \
      "${extra_args[@]}" \
      -np "${NP}" \
      -t "${THREADS}" \
      -b "${BATCH}" \
      -ub "${UBATCH}" \
      -fa "${FA}" \
      --jinja \
      --host "${BENCH_HOST}" \
      --port "${BENCH_PORT}"
  ) >>"${log}" 2>&1 &
  SERVER_PID=$!

  local load_ok="fail" vram="?" rss="?" prompt_tps="—" gen_tps="—" ttft="—" notes=""
  local prompt_n="" gen_n="" sample=""

  if wait_ready; then
    load_ok="ok"
    sleep 1
    vram="$(gpu_mem_used)"
    rss="$(rss_kib "${SERVER_PID}")"
    local slot_ctx
    slot_ctx="$(curl -sS --max-time 5 "http://${BENCH_HOST}:${BENCH_PORT}/props" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["default_generation_settings"]["n_ctx"])' 2>/dev/null || echo "?")"
    notes="n_ctx_slot=${slot_ctx}"
    if [[ "${slot_ctx}" != "?" ]] && [[ "${slot_ctx}" != "${ctx}" ]]; then
      notes+=" (CAPPED vs -c ${ctx})"
    fi

    local prompt payload
    prompt="$(make_prompt "${PROMPT_TOKENS}")"
    payload="$(printf '%s' "${prompt}" | python3 -c '
import json, sys
model, max_tokens = sys.argv[1], int(sys.argv[2])
prompt = sys.stdin.read()
print(json.dumps({
  "model": model,
  "messages": [{"role": "user", "content": prompt}],
  "max_tokens": max_tokens,
  "temperature": 0,
}))
' "${MODEL_ALIAS}" "${MAX_TOKENS}")"

    local http
    http="$(curl -sS -o "${resp}" -w '%{http_code}' --max-time "${REQ_TIMEOUT_S}" \
      -X POST "http://${BENCH_HOST}:${BENCH_PORT}/v1/chat/completions" \
      -H 'Content-Type: application/json' \
      -H 'Authorization: Bearer local' \
      -d "${payload}" || true)"

    if [[ "${http}" == "200" ]]; then
      local parsed
      parsed="$(parse_timings "${resp}")"
      IFS='|' read -r _st prompt_n prompt_tps gen_n gen_tps ttft sample <<<"${parsed}"
      notes+="; prompt_n=${prompt_n} gen_n=${gen_n}"
      if [[ -n "${sample}" ]]; then
        notes+="; sample=${sample}"
      fi
    else
      notes+="; request HTTP ${http:-err}"
      if grep -qiE 'out of memory|failed to allocate|CUDA error' "${log}"; then
        notes+="; OOM/CUDA in log"
        load_ok="oom"
      fi
      tail -n 40 "${log}" >>"${LOG_DIR}/${name}-tail.txt" || true
    fi
  else
    if grep -qiE 'out of memory|failed to allocate|CUDA error|ggml_backend.*alloc' "${log}"; then
      load_ok="oom"
      notes="failed to become ready (OOM/alloc)"
    else
      notes="failed to become ready (timeout/crash)"
    fi
    # Capture last log lines for the doc
    tail -n 30 "${log}" >"${LOG_DIR}/${name}-tail.txt" || true
    vram="$(gpu_mem_used)"
  fi

  # Format RSS MiB for readability
  local rss_mib="?"
  if [[ "${rss}" =~ ^[0-9]+$ ]]; then
    rss_mib="$(python3 -c "print(f'{int(\"${rss}\")/1024:.0f}')")"
  fi

  printf '%s\n' "${name}|${ctx}|${ctk}|${ctv}|${kv_label}|${load_ok}|${vram}|${rss_mib}|${prompt_tps}|${gen_tps}|${ttft}|${notes}" \
    >>"${LOG_DIR}/results.tsv"

  echo "  load=${load_ok} VRAM=${vram} MiB RSS≈${rss_mib} MiB prompt_tps=${prompt_tps} gen_tps=${gen_tps} ttft_ms=${ttft}"
  echo "  notes: ${notes}"

  cleanup
  sleep 2
}

write_markdown() {
  local dated
  dated="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  local model_base
  model_base="$(basename "${MODEL_PATH}")"

  {
    cat <<EOF
# Context ladder (measured)

Host measurements for extending usable context on the RTX 2070 + ~30 GiB RAM box.
Generated by \`scripts/bench-context.sh\` on **${dated}**.

## Setup

| Field | Value |
|---|---|
| Model | \`${model_base}\` |
| Binary | \`${LLAMA_SERVER_BIN}\` |
| NGL / FA / threads | ${NGL} / ${FA} / ${THREADS} |
| Bench prompt | ~${PROMPT_TOKENS} synthetic tokens, \`max_tokens=${MAX_TOKENS}\`, temperature 0 |
| Bench port | ${BENCH_HOST}:${BENCH_PORT} |

## Results

| Preset | CTX | KV type | KV residency | Load | Idle VRAM (MiB) | RSS (MiB) | Prompt tok/s | Gen tok/s | TTFT (ms) | Notes |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---|
EOF

    while IFS='|' read -r name ctx ctk ctv kv load vram rss ptps gtps ttft notes; do
      printf '| `%s` | %s | %s/%s | %s | %s | %s | %s | %s | %s | %s | %s |\n' \
        "${name}" "${ctx}" "${ctk}" "${ctv}" "${kv}" "${load}" "${vram}" "${rss}" \
        "${ptps}" "${gtps}" "${ttft}" "${notes}"
    done <"${LOG_DIR}/results.tsv"

    cat <<'EOF'

## Interpretation

EOF
  } >"${OUT_MD}"
}

# --- main ---
: >"${LOG_DIR}/results.tsv"
stop_unit

for row in "${PRESETS[@]}"; do
  IFS='|' read -r name ctx ctk ctv kvo <<<"${row}"
  run_preset "${name}" "${ctx}" "${ctk}" "${ctv}" "${kvo}"
done

write_markdown

# Append interpretation after we have numbers (filled by post-pass below via python)
python3 - "${OUT_MD}" "${LOG_DIR}/results.tsv" <<'PY'
import sys
from pathlib import Path

md_path = Path(sys.argv[1])
tsv = Path(sys.argv[2]).read_text().strip().splitlines()
rows = []
for line in tsv:
    p = line.split("|")
    if len(p) < 12:
        continue
    rows.append({
        "name": p[0], "ctx": int(p[1]), "ctk": p[2], "ctv": p[3], "kv": p[4],
        "load": p[5], "vram": p[6], "rss": p[7], "ptps": p[8], "gtps": p[9],
        "ttft": p[10], "notes": p[11],
    })

gpu_ok = [r for r in rows if r["kv"] == "GPU" and r["load"] == "ok"]
ram_ok = [r for r in rows if r["kv"] == "RAM" and r["load"] == "ok"]
long_gpu = max(gpu_ok, key=lambda r: r["ctx"]) if gpu_ok else None
# Prefer 128k Q8 if ok, else highest RAM ok
long_ram = None
for r in ram_ok:
    if r["name"] == "ram-128k-q8":
        long_ram = r
        break
if long_ram is None and ram_ok:
    long_ram = max(ram_ok, key=lambda r: r["ctx"])

lines = []
lines.append("- **daily** remains the speed default: Q8 KV @ 32k on GPU.")
if long_gpu:
    lines.append(
        f"- **long-gpu** candidate: `{long_gpu['name']}` "
        f"(CTX={long_gpu['ctx']}, {long_gpu['ctk']}/{long_gpu['ctv']}, KV on GPU) — "
        f"idle VRAM ≈ {long_gpu['vram']} MiB, gen ≈ {long_gpu['gtps']} tok/s."
    )
else:
    lines.append("- **long-gpu**: no stable on-GPU preset beyond daily in this run.")
if long_ram:
    lines.append(
        f"- **long-ram** candidate: `{long_ram['name']}` "
        f"(CTX={long_ram['ctx']}, {long_ram['ctk']}/{long_ram['ctv']}, `--no-kv-offload`) — "
        f"RSS ≈ {long_ram['rss']} MiB, gen ≈ {long_ram['gtps']} tok/s. "
        "Expect a large latency cliff vs GPU KV on the i7-6700."
    )
else:
    lines.append("- **long-ram**: no RAM-KV preset loaded successfully in this run.")
lines.append("- Stop a rung on OOM or unusable latency; do not change the daily driver without an explicit `switch-context.sh` call.")
lines.append("- **ninfer-2070** remains deferred: only revisit as a narrow hot/warm KV pager if `long-ram` is correct but too slow for real use.")

text = md_path.read_text()
# Replace trailing Interpretation placeholder section body
marker = "## Interpretation\n"
idx = text.find(marker)
if idx >= 0:
    text = text[: idx + len(marker)] + "\n" + "\n".join(lines) + "\n"
    md_path.write_text(text)

# Also write machine-readable picks for switch-context alignment
picks = Path(sys.argv[2]).with_name("picks.env")
with picks.open("w") as f:
    if long_gpu:
        f.write(f"LONG_GPU_PRESET={long_gpu['name']}\n")
        f.write(f"LONG_GPU_CTX={long_gpu['ctx']}\n")
        f.write(f"LONG_GPU_CTK={long_gpu['ctk']}\n")
        f.write(f"LONG_GPU_CTV={long_gpu['ctv']}\n")
        f.write("LONG_GPU_KV_OFFLOAD=1\n")
    if long_ram:
        f.write(f"LONG_RAM_PRESET={long_ram['name']}\n")
        f.write(f"LONG_RAM_CTX={long_ram['ctx']}\n")
        f.write(f"LONG_RAM_CTK={long_ram['ctk']}\n")
        f.write(f"LONG_RAM_CTV={long_ram['ctv']}\n")
        f.write("LONG_RAM_KV_OFFLOAD=0\n")
print(f"Wrote interpretation + {picks}")
PY

echo
echo "Wrote ${OUT_MD}"
if [[ "${STOPPED_UNIT}" == "1" ]] || [[ "${RESTORE}" == "1" ]]; then
  restore_daily
fi

echo "Done."
