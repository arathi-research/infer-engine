#!/usr/bin/env bash
# P0/P1 speculative-decode gates on the daily Q5 profile.
# Stops infer-qwen for the duration; restores non-spec daily when finished
# unless --no-restore is passed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${ENV_FILE:-${ROOT_DIR}/infer-server.env}"
UNIT="${UNIT:-infer-qwen.service}"
BENCH_PORT="${BENCH_PORT:-18080}"
BENCH_HOST="${BENCH_HOST:-127.0.0.1}"
OUT_MD="${OUT_MD:-${ROOT_DIR}/docs/ops/speculative-gates.md}"
LOG_DIR="${LOG_DIR:-${ROOT_DIR}/.bench-logs/spec}"
PROMPT_TOKENS="${PROMPT_TOKENS:-2048}"
MAX_TOKENS="${MAX_TOKENS:-128}"
LOAD_TIMEOUT_S="${LOAD_TIMEOUT_S:-240}"
REQ_TIMEOUT_S="${REQ_TIMEOUT_S:-600}"
WARMUP_RUNS="${WARMUP_RUNS:-1}"
TIMED_RUNS="${TIMED_RUNS:-3}"
RESTORE=1
PHASES="${PHASES:-baseline,ngram}"

usage() {
  cat <<EOF
Usage: $(basename "$0") [--no-restore] [--phases LIST] [--draft-model PATH] [--out PATH]

Phases (comma-separated): baseline, ngram, draft, draft-q8
Writes ${OUT_MD} and restores daily (unless --no-restore).
EOF
}

DRAFT_MODEL="${DRAFT_MODEL:-}"
DRAFT_MODEL_Q8="${DRAFT_MODEL_Q8:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-restore) RESTORE=0; shift ;;
    --port) BENCH_PORT="$2"; shift 2 ;;
    --out) OUT_MD="$2"; shift 2 ;;
    --phases) PHASES="$2"; shift 2 ;;
    --draft-model) DRAFT_MODEL="$2"; shift 2 ;;
    --draft-model-q8) DRAFT_MODEL_Q8="$2"; shift 2 ;;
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
CTX="${CTX:-32768}"
CTK="${CTK:-q8_0}"
CTV="${CTV:-q8_0}"

mkdir -p "${LOG_DIR}" "$(dirname "${OUT_MD}")"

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
    echo "Stopping ${UNIT} for speculative bench…"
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
  echo "Restoring non-spec daily and restarting ${UNIT}…"
  # Clear speculative knobs so default daily stays sacred.
  for key in SPEC_TYPE SPEC_DRAFT_MODEL SPEC_DRAFT_N_MAX SPEC_DRAFT_NGL \
             SPEC_NGRAM_SIZE_N SPEC_NGRAM_SIZE_M SPEC_NGRAM_MIN_HITS; do
    if grep -qE "^[[:space:]]*${key}=" "${ENV_FILE}"; then
      local tmp
      tmp="$(mktemp)"
      sed -E "s|^[[:space:]]*${key}=.*|${key}=|" "${ENV_FILE}" >"${tmp}"
      mv "${tmp}" "${ENV_FILE}"
    fi
  done
  CONTEXT_PROFILE=daily \
  CTX=32768 CTK=q8_0 CTV=q8_0 KV_OFFLOAD=1 \
  "${ROOT_DIR}/scripts/switch-context.sh" daily || {
    systemctl --user start "${UNIT}" || true
  }
}

gpu_mem_used() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -d ' ' || echo "?"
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

make_prompt() {
  local target_tokens="$1"
  local mode="${2:-pad}"
  local chars=$((target_tokens * 4))
  if [[ "${mode}" == "code" ]]; then
    local chunk=$'def compute_score(items):\n    total = 0\n    for item in items:\n        total += item.value\n    return total\n\n'
    local out=""
    while (( ${#out} < chars )); do
      out+="${chunk}"
    done
    out="${out:0:${chars}}"
    printf 'Continue this Python module with a docstring and a unit test for compute_score. Keep style consistent.\n\n%s\n' "${out}"
  else
    local chunk="The quick brown fox jumps over the lazy dog. Context filler line for ladder bench. "
    local out=""
    while (( ${#out} < chars )); do
      out+="${chunk}"
    done
    out="${out:0:${chars}}"
    printf 'Summarize the following padding in one short sentence, then say DONE.\n\n%s\n' "${out}"
  fi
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
    print(f"parse_error|{e}|||||||")
    sys.exit(0)
t = data.get("timings") or {}
prompt_n = t.get("prompt_n", "")
prompt_tps = t.get("prompt_per_second", "")
gen_n = t.get("predicted_n", "")
gen_tps = t.get("predicted_per_second", "")
prompt_ms = t.get("prompt_ms", "")
ttft = f"{float(prompt_ms):.1f}" if prompt_ms != "" else ""
draft_n = t.get("draft_n", data.get("draft_n", ""))
draft_accepted = t.get("draft_n_accepted", data.get("draft_n_accepted", ""))
content = ""
try:
    content = data["choices"][0]["message"]["content"]
except Exception:
    pass
content = (content or "").replace("\n", " ").strip()[:80]
print(f"ok|{prompt_n}|{prompt_tps}|{gen_n}|{gen_tps}|{ttft}|{draft_n}|{draft_accepted}|{content}")
PY
}

# NOTE: must not run under command substitution — SERVER_PID must stay in this shell.
start_server() {
  local name="$1"
  shift
  CURRENT_LOG="${LOG_DIR}/${name}.log"
  cleanup
  # Ensure prior holders on the bench port / GPU are gone.
  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${BENCH_PORT}/tcp" 2>/dev/null || true
  fi
  pkill -f "${LLAMA_SERVER_BIN}.*--port ${BENCH_PORT}" 2>/dev/null || true
  sleep 1
  : >"${CURRENT_LOG}"
  (
    export LD_LIBRARY_PATH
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

ensure_gpu_free() {
  local used
  used="$(gpu_mem_used)"
  if [[ "${used}" =~ ^[0-9]+$ ]] && (( used > 500 )); then
    echo "WARNING: GPU still using ${used} MiB before start; killing leftover llama-server…" >&2
    pkill -f "${LLAMA_SERVER_BIN}" 2>/dev/null || true
    sleep 2
    used="$(gpu_mem_used)"
    echo "  after cleanup: ${used} MiB" >&2
  fi
}

run_smoke_quality() {
  local base="http://${BENCH_HOST}:${BENCH_PORT}"
  local resp="${LOG_DIR}/smoke-resp.json"
  local http
  http="$(curl -sS -o "${resp}" -w '%{http_code}' --max-time 60 \
    -X POST "${base}/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -H 'Authorization: Bearer local' \
    -d "{
      \"model\": \"${MODEL_ALIAS}\",
      \"messages\": [{\"role\": \"user\", \"content\": \"Reply with exactly: ok\"}],
      \"max_tokens\": 16,
      \"temperature\": 0
    }" || true)"
  if [[ "${http}" != "200" ]]; then
    echo "FAIL|HTTP ${http}"
    return
  fi
  if grep -qi '"content"[[:space:]]*:[[:space:]]*"[^"]*ok' "${resp}"; then
    echo "PASS|ok"
  elif grep -q '"content"' "${resp}"; then
    local sample
    sample="$(python3 -c 'import json; d=json.load(open("'"${resp}"'")); print((d["choices"][0]["message"]["content"] or "")[:40])' 2>/dev/null || echo "?")"
    echo "WEAK|${sample}"
  else
    echo "FAIL|no content"
  fi
}

median_f() {
  python3 -c '
import sys
vals=sorted(float(x) for x in sys.argv[1:] if x not in ("","—","?"))
if not vals:
    print("—")
elif len(vals)%2:
    print(f"{vals[len(vals)//2]:.3f}")
else:
    print(f"{(vals[len(vals)//2-1]+vals[len(vals)//2])/2:.3f}")
' "$@"
}

run_case() {
  local name="$1"
  local prompt_mode="$2"
  shift 2
  local extra_args=("$@")
  ensure_gpu_free
  start_server "${name}" "${extra_args[@]}"
  local log="${CURRENT_LOG}"

  local load_ok="fail" vram="?" smoke="—" notes=""
  local gen_samples=() prompt_samples=() draft_n_acc="" draft_n_tot=""

  if wait_ready; then
    load_ok="ok"
    sleep 1
    vram="$(gpu_mem_used)"
    smoke="$(run_smoke_quality)"

    local prompt payload i resp parsed
    prompt="$(make_prompt "${PROMPT_TOKENS}" "${prompt_mode}")"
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
        if grep -qiE 'out of memory|failed to allocate|CUDA error' "${log}"; then
          load_ok="oom"
          notes+="; OOM"
          break
        fi
        continue
      fi
      if (( i <= WARMUP_RUNS )); then
        continue
      fi
      parsed="$(parse_timings "${resp}")"
      IFS='|' read -r _st prompt_n prompt_tps gen_n gen_tps ttft draft_n draft_acc sample <<<"${parsed}"
      prompt_samples+=("${prompt_tps}")
      gen_samples+=("${gen_tps}")
      if [[ -n "${draft_n}" && "${draft_n}" != "" ]]; then
        draft_n_tot="${draft_n}"
        draft_n_acc="${draft_acc}"
      fi
      notes+=" run${i}=${gen_tps}"
    done
  else
    if grep -qiE 'out of memory|failed to allocate|CUDA error|ggml_backend.*alloc' "${log}"; then
      load_ok="oom"
      notes="failed to become ready (OOM/alloc)"
    else
      notes="failed to become ready (timeout/crash)"
    fi
    vram="$(gpu_mem_used)"
    tail -n 40 "${log}" >"${LOG_DIR}/${name}-tail.txt" || true
  fi

  local gen_med prompt_med
  gen_med="$(median_f "${gen_samples[@]:-}")"
  prompt_med="$(median_f "${prompt_samples[@]:-}")"

  printf '%s\n' "${name}|${prompt_mode}|${load_ok}|${vram}|${prompt_med}|${gen_med}|${draft_n_tot}|${draft_n_acc}|${smoke}|${notes}" \
    >>"${LOG_DIR}/results.tsv"

  echo "  [${name}/${prompt_mode}] load=${load_ok} VRAM=${vram} prompt_med=${prompt_med} gen_med=${gen_med} smoke=${smoke}"
  echo "  notes: ${notes}"
  cleanup
  sleep 2
}

# --- main ---
: >"${LOG_DIR}/results.tsv"
stop_unit

IFS=',' read -ra PHASE_ARR <<<"${PHASES}"
for phase in "${PHASE_ARR[@]}"; do
  phase="$(echo "${phase}" | tr -d ' ')"
  case "${phase}" in
    baseline)
      echo "=== baseline (no speculative) ==="
      run_case "baseline-pad" "pad"
      run_case "baseline-code" "code"
      ;;
    ngram)
      echo "=== ngram-simple (defaults) ==="
      run_case "ngram-default-pad" "pad" --spec-type ngram-simple
      run_case "ngram-default-code" "code" --spec-type ngram-simple
      echo "=== ngram-simple (size_n=8 size_m=32 min_hits=1) ==="
      run_case "ngram-tuned-pad" "pad" \
        --spec-type ngram-simple \
        --spec-ngram-simple-size-n 8 \
        --spec-ngram-simple-size-m 32 \
        --spec-ngram-simple-min-hits 1
      run_case "ngram-tuned-code" "code" \
        --spec-type ngram-simple \
        --spec-ngram-simple-size-n 8 \
        --spec-ngram-simple-size-m 32 \
        --spec-ngram-simple-min-hits 1
      ;;
    draft)
      if [[ -z "${DRAFT_MODEL}" ]]; then
        echo "draft phase requested but --draft-model missing; skip" >&2
        continue
      fi
      echo "=== draft-simple (${DRAFT_MODEL}) ==="
      run_case "draft-q4-pad" "pad" \
        --spec-type draft-simple \
        --spec-draft-model "${DRAFT_MODEL}" \
        --spec-draft-n-max 4 \
        --spec-draft-ngl 999
      run_case "draft-q4-code" "code" \
        --spec-type draft-simple \
        --spec-draft-model "${DRAFT_MODEL}" \
        --spec-draft-n-max 4 \
        --spec-draft-ngl 999
      run_case "draft-q4-n8-code" "code" \
        --spec-type draft-simple \
        --spec-draft-model "${DRAFT_MODEL}" \
        --spec-draft-n-max 8 \
        --spec-draft-ngl 999
      ;;
    draft-q8)
      if [[ -z "${DRAFT_MODEL_Q8}" ]]; then
        echo "draft-q8 phase requested but --draft-model-q8 missing; skip" >&2
        continue
      fi
      echo "=== draft-simple Q8 (${DRAFT_MODEL_Q8}) ==="
      run_case "draft-q8-code" "code" \
        --spec-type draft-simple \
        --spec-draft-model "${DRAFT_MODEL_Q8}" \
        --spec-draft-n-max 4 \
        --spec-draft-ngl 999
      ;;
    *)
      echo "Unknown phase: ${phase}" >&2
      exit 1
      ;;
  esac
done

python3 - "${OUT_MD}" "${LOG_DIR}/results.tsv" "${MODEL_PATH}" "${LLAMA_SERVER_BIN}" <<'PY'
import sys
from pathlib import Path
from datetime import datetime, timezone

out, tsv_path, model, binary = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
rows = []
for line in tsv_path.read_text().strip().splitlines():
    p = line.split("|")
    if len(p) < 10:
        continue
    rows.append({
        "name": p[0], "mode": p[1], "load": p[2], "vram": p[3],
        "ptps": p[4], "gtps": p[5], "draft_n": p[6], "draft_acc": p[7],
        "smoke": p[8], "notes": p[9],
    })

def fnum(x):
    try:
        return float(x)
    except Exception:
        return None

baseline_pad = next((r for r in rows if r["name"] == "baseline-pad"), None)
baseline_code = next((r for r in rows if r["name"] == "baseline-code"), None)
base_pad = fnum(baseline_pad["gtps"]) if baseline_pad else None
base_code = fnum(baseline_code["gtps"]) if baseline_code else None

def gate_for(r, base):
    g = fnum(r["gtps"])
    if r["load"] == "oom":
        return "NO-GO (OOM)"
    if base is None or g is None or base <= 0:
        return "INCOMPLETE"
    pct = (g / base - 1.0) * 100.0
    smoke = r["smoke"].split("|", 1)[0]
    smoke_ok = smoke in ("PASS", "WEAK")
    if r["name"].startswith("ngram"):
        if pct >= 15 and smoke == "PASS":
            return f"GO (+{pct:.1f}%)"
        if 5 <= pct < 15 and smoke_ok:
            return f"WEAK-GO (+{pct:.1f}%)"
        return f"NO-GO ({pct:+.1f}%, smoke={smoke})"
    if r["name"].startswith("draft"):
        if pct >= 20 and smoke == "PASS":
            return f"GO (+{pct:.1f}%)"
        if pct >= 10 and smoke_ok:
            return f"WEAK (+{pct:.1f}% — below 20% GO)"
        return f"NO-GO ({pct:+.1f}%, smoke={smoke})"
    return "baseline"

lines = []
lines.append("# Speculative decoding gates (measured)")
lines.append("")
lines.append(f"Generated **{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}** by `scripts/bench-spec.sh`.")
lines.append("")
lines.append("## Setup")
lines.append("")
lines.append("| Field | Value |")
lines.append("|---|---|")
lines.append(f"| Target model | `{Path(model).name}` |")
lines.append(f"| Binary | `{binary}` |")
lines.append("| Profile | daily-like: CTX=32768, Q8 KV GPU, NGL=999 |")
lines.append("| Bench | ~2048 prompt tokens, max_tokens=128, temperature 0, median of timed runs |")
lines.append("")
lines.append("## Results")
lines.append("")
lines.append("| Case | Prompt | Load | Idle VRAM | Prompt tok/s | Gen tok/s | Draft n / accepted | Smoke | Gate vs baseline | Notes |")
lines.append("|---|---|---|---:|---:|---:|---|---|---|---|")
for r in rows:
    base = base_code if r["mode"] == "code" else base_pad
    gate = gate_for(r, base) if not r["name"].startswith("baseline") else "—"
    draft = f"{r['draft_n']}/{r['draft_acc']}" if r["draft_n"] else "—"
    lines.append(
        f"| `{r['name']}` | {r['mode']} | {r['load']} | {r['vram']} | {r['ptps']} | {r['gtps']} | {draft} | {r['smoke']} | {gate} | {r['notes'][:80]} |"
    )

# Overall P0/P1 verdicts
ngram_rows = [r for r in rows if r["name"].startswith("ngram") and r["load"] == "ok"]
draft_rows = [r for r in rows if r["name"].startswith("draft") and r["load"] == "ok"]
draft_oom = any(r["load"] == "oom" for r in rows if r["name"].startswith("draft"))

def best_pct(cands, base):
    best = None
    for r in cands:
        g = fnum(r["gtps"])
        if g is None or base is None or base <= 0:
            continue
        pct = (g / base - 1.0) * 100.0
        if best is None or pct > best[0]:
            best = (pct, r)
    return best

lines.append("")
lines.append("## Verdicts")
lines.append("")
p0 = best_pct([r for r in ngram_rows if r["mode"] == "code"], base_code) or best_pct(ngram_rows, base_pad)
if p0:
    pct, r = p0
    smoke = r["smoke"].split("|", 1)[0]
    if pct >= 15 and smoke == "PASS":
        p0v = f"**P0 ngram: GO** (`{r['name']}` +{pct:.1f}% gen, smoke PASS)"
    elif pct >= 5 and smoke in ("PASS", "WEAK"):
        p0v = f"**P0 ngram: WEAK-GO** (`{r['name']}` +{pct:.1f}% gen) — optional profile; proceed to P1"
    else:
        p0v = f"**P0 ngram: NO-GO** (best `{r['name']}` {pct:+.1f}%) — skip shipping ngram; proceed to P1"
else:
    p0v = "**P0 ngram: INCOMPLETE** (no successful ngram rows)"
lines.append(f"- {p0v}")

if draft_oom and not draft_rows:
    lines.append("- **P1 draft: NO-GO (OOM)** — cannot fit draft beside Q5 at daily CTX")
elif draft_rows:
    p1 = best_pct([r for r in draft_rows if r["mode"] == "code"], base_code) or best_pct(draft_rows, base_pad)
    if p1:
        pct, r = p1
        smoke = r["smoke"].split("|", 1)[0]
        vram = r["vram"]
        try:
            headroom = 8192 - int(vram)
        except Exception:
            headroom = None
        fit = "FIT" if (headroom is None or headroom >= 200) else "TIGHT"
        if pct >= 20 and smoke == "PASS" and (headroom is None or headroom >= 200):
            p1v = f"**P1 draft: GO** (`{r['name']}` +{pct:.1f}%, VRAM={vram}, {fit})"
        elif pct < 10:
            p1v = f"**P1 draft: NO-GO** (best `{r['name']}` {pct:+.1f}%)"
        else:
            p1v = f"**P1 draft: WEAK / measure-only** (`{r['name']}` +{pct:.1f}%, below 20% GO; VRAM={vram})"
        lines.append(f"- {p1v}")
    else:
        lines.append("- **P1 draft: INCOMPLETE**")
elif any(r["name"].startswith("draft") for r in rows):
    lines.append("- **P1 draft: NO-GO / fail-to-load**")
else:
    lines.append("- **P1 draft:** not run in this pass")

lines.append("")
lines.append("## Ops note")
lines.append("")
lines.append("- Default `daily` remains non-speculative until an operator opts into a `*-spec` profile.")
lines.append("- Restore path clears `SPEC_*` knobs and runs `switch-context.sh daily`.")
lines.append("")

out.write_text("\n".join(lines) + "\n")
print(f"Wrote {out}")
PY

echo
echo "Wrote ${OUT_MD}"
if [[ "${STOPPED_UNIT}" == "1" ]] || [[ "${RESTORE}" == "1" ]]; then
  restore_daily
fi
echo "Done."
