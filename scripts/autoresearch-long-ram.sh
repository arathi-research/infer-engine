#!/usr/bin/env bash
# Autoresearch driver for long-ram gen tok/s (≥6.72 with needle PASS).
# One invocation = one candidate iteration (or a documented no-op for #8).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${ENV_FILE:-${ROOT_DIR}/infer-server.env}"
UNIT="${UNIT:-infer-qwen.service}"
LOG_DIR="${ROOT_DIR}/.bench-logs"
TSV="${LOG_DIR}/autoresearch.tsv"
STATE="${LOG_DIR}/autoresearch-state.env"
SNAP="${LOG_DIR}/autoresearch-long-ram-good.env"
RESULT_DOC="${ROOT_DIR}/docs/legacy/autoresearch-result.md"
BASELINE_DOC="${ROOT_DIR}/docs/legacy/autoresearch-baseline.md"
SWITCH="${SCRIPT_DIR}/switch-context.sh"
SMOKE="${SCRIPT_DIR}/smoke-context.sh"

BASELINE_GEN=5.6
GATE_GEN=6.72
STRETCH_GEN=10.0
NEEDLE_TOKENS=41610
MAX_ITERS=8
MAX_WALL_H=72
SECRET_CODE="${SECRET_CODE:-NEBULA-7749}"

# Knobs restored to known-good long-ram between trials.
LONG_RAM_KEYS=(
  CONTEXT_PROFILE CTX CTK CTV KV_OFFLOAD
  ROPE_SCALING ROPE_SCALE YARN_ORIG_CTX OVERRIDE_KV
  NGL THREADS BATCH UBATCH FA
)

usage() {
  cat <<EOF
Usage: $(basename "$0") <command>

  next              Run the next queued candidate (one iteration)
  status            Print state + last TSV rows
  reset             Clear state/TSV progress (keeps baseline docs)
  finish            Write result if needed + restore daily
  replay-baseline   Measure frozen long-ram needle then restore daily
  restore-daily     Force CONTEXT_PROFILE=daily
  restore-long-ram  Restore known-good long-ram snapshot (no needle)

State: ${STATE}
Log:   ${TSV}
Gate:  needle PASS + gen_tok/s ≥ ${GATE_GEN} (baseline ${BASELINE_GEN})
Budget: ${MAX_ITERS} iters or ${MAX_WALL_H}h
EOF
}

mkdir -p "${LOG_DIR}"

env_get() {
  local key="$1"
  if [[ ! -f "${ENV_FILE}" ]]; then
    echo ""
    return
  fi
  grep -E "^[[:space:]]*${key}=" "${ENV_FILE}" | head -n1 | cut -d= -f2- || true
}

set_or_add_env() {
  local key="$1"
  local value="$2"
  local tmp
  tmp="$(mktemp)"
  if grep -qE "^[[:space:]]*${key}=" "${ENV_FILE}"; then
    local esc="${value//\\/\\\\}"
    esc="${esc//&/\\&}"
    sed -E "s|^[[:space:]]*${key}=.*|${key}=${esc}|" "${ENV_FILE}" >"${tmp}"
  else
    cat "${ENV_FILE}" >"${tmp}"
    echo "${key}=${value}" >>"${tmp}"
  fi
  mv "${tmp}" "${ENV_FILE}"
}

wait_ready() {
  local host port base_url i
  host="$(env_get HOST)"; host="${host:-127.0.0.1}"
  port="$(env_get PORT)"; port="${port:-8080}"
  base_url="http://${host}:${port}"
  for i in $(seq 1 180); do
    if curl -sS -o /dev/null -w '%{http_code}' --max-time 2 "${base_url}/v1/models" 2>/dev/null | grep -q '^200$'; then
      echo "Ready after ~${i}s"
      return 0
    fi
    sleep 1
  done
  echo "Timed out waiting for ${base_url}/v1/models after 180s" >&2
  systemctl --user status "${UNIT}" --no-pager >&2 || true
  return 1
}

restart_unit() {
  systemctl --user restart "${UNIT}"
  wait_ready
}

snapshot_long_ram_good() {
  # Capture current env knobs as known-good long-ram (call after applying stock long-ram).
  : >"${SNAP}"
  local k
  for k in "${LONG_RAM_KEYS[@]}"; do
    echo "${k}=$(env_get "${k}")" >>"${SNAP}"
  done
  # Also keep MODEL_PATH / binary for rebuild rollback notes
  echo "MODEL_PATH=$(env_get MODEL_PATH)" >>"${SNAP}"
  echo "LLAMA_SERVER_BIN=$(env_get LLAMA_SERVER_BIN)" >>"${SNAP}"
}

restore_from_snap() {
  if [[ ! -f "${SNAP}" ]]; then
    echo "No known-good snapshot at ${SNAP}; applying switch-context long-ram" >&2
    "${SWITCH}" long-ram
    snapshot_long_ram_good
    return
  fi
  local line key value
  while IFS= read -r line || [[ -n "${line}" ]]; do
    [[ -z "${line}" || "${line}" == \#* ]] && continue
    key="${line%%=*}"
    value="${line#*=}"
    set_or_add_env "${key}" "${value}"
  done <"${SNAP}"
  restart_unit
}

ensure_tsv_header() {
  if [[ ! -f "${TSV}" ]]; then
    printf 'ts\titer\tcandidate\tsub\tknobs\tneedle\tprompt_tok_s\tgen_tok_s\tgate\tnotes\n' >"${TSV}"
  fi
}

load_state() {
  if [[ -f "${STATE}" ]]; then
    # shellcheck disable=SC1090
    source "${STATE}"
  fi
  NEXT_CANDIDATE="${NEXT_CANDIDATE:-1}"
  ITERS_DONE="${ITERS_DONE:-0}"
  STARTED_EPOCH="${STARTED_EPOCH:-}"
  OUTCOME="${OUTCOME:-}"
  BEST_GEN="${BEST_GEN:-0}"
  BEST_KNOBS="${BEST_KNOBS:-}"
  BEST_CANDIDATE="${BEST_CANDIDATE:-}"
  LLAMA_PIN_BEFORE="${LLAMA_PIN_BEFORE:-}"
}

save_state() {
  cat >"${STATE}" <<EOF
NEXT_CANDIDATE=${NEXT_CANDIDATE}
ITERS_DONE=${ITERS_DONE}
STARTED_EPOCH=${STARTED_EPOCH}
OUTCOME=${OUTCOME}
BEST_GEN=${BEST_GEN}
BEST_KNOBS='${BEST_KNOBS}'
BEST_CANDIDATE=${BEST_CANDIDATE}
LLAMA_PIN_BEFORE=${LLAMA_PIN_BEFORE}
EOF
}

init_run_if_needed() {
  load_state
  if [[ -z "${STARTED_EPOCH}" ]]; then
    STARTED_EPOCH="$(date +%s)"
    NEXT_CANDIDATE=1
    ITERS_DONE=0
    OUTCOME=""
    BEST_GEN=0
    BEST_KNOBS=""
    BEST_CANDIDATE=""
    LLAMA_PIN_BEFORE="$(git -C $HOME/app/llama.cpp rev-parse --short HEAD 2>/dev/null || echo unknown)"
    save_state
    ensure_tsv_header
    echo "Autoresearch started at epoch ${STARTED_EPOCH} (pin=${LLAMA_PIN_BEFORE})"
  fi
  # Ensure known-good long-ram snapshot exists (stock profile + current globals).
  if [[ ! -f "${SNAP}" ]]; then
    echo "Seeding known-good long-ram snapshot…"
    "${SWITCH}" long-ram
    # Stock long-ram profile keys from switch-context; keep THREADS/BATCH/FA/NGL from env.
    snapshot_long_ram_good
  fi
}

budget_exhausted() {
  load_state
  if [[ -n "${OUTCOME}" ]]; then
    return 0
  fi
  if (( ITERS_DONE >= MAX_ITERS )); then
    return 0
  fi
  if [[ -n "${STARTED_EPOCH}" ]]; then
    local now elapsed
    now="$(date +%s)"
    elapsed=$((now - STARTED_EPOCH))
    if (( elapsed >= MAX_WALL_H * 3600 )); then
      return 0
    fi
  fi
  return 1
}

apply_knobs() {
  # apply_knobs KEY=VAL KEY=VAL ...
  local pair key value
  for pair in "$@"; do
    key="${pair%%=*}"
    value="${pair#*=}"
    set_or_add_env "${key}" "${value}"
  done
}

run_needle() {
  # Sets: NEEDLE_OK GEN_TOKS PROMPT_TOKS NEEDLE_NOTES
  local log tmp rc
  local old_opts
  old_opts="$(set +o | grep -E '^(set \+o|set -o) errexit' || true)"
  log="$(mktemp)"
  tmp="$(mktemp)"
  NEEDLE_OK=0
  GEN_TOKS=""
  PROMPT_TOKS=""
  NEEDLE_NOTES=""

  set +e
  NEEDLE_PROMPT_TOKENS="${NEEDLE_TOKENS}" SECRET_CODE="${SECRET_CODE}" \
    "${SMOKE}" --tokens "${NEEDLE_TOKENS}" >"${log}" 2>&1
  rc=$?
  # Do NOT re-enable errexit here — callers manage set -e; bare set -e aborts cmd_next.
  set +e
  cat "${log}"
  if grep -q "OK: needle found" "${log}"; then
    NEEDLE_OK=1
  fi
  if grep -Eo 'prompt_tok/s=[0-9.]+' "${log}" | tail -1 >"${tmp}"; then
    PROMPT_TOKS="$(sed 's/prompt_tok\/s=//' "${tmp}")"
  fi
  if grep -Eo 'gen_tok/s=[0-9.]+' "${log}" | tail -1 >"${tmp}"; then
    GEN_TOKS="$(sed 's/gen_tok\/s=//' "${tmp}")"
  fi
  # Fallback: smoke writes timings into RESP even when needle FAIL
  if [[ -z "${GEN_TOKS}" || -z "${PROMPT_TOKS}" ]] && [[ -f /tmp/infer-server-smoke-context.json ]]; then
    eval "$(python3 - <<'PY'
import json
try:
    t = json.load(open("/tmp/infer-server-smoke-context.json")).get("timings") or {}
    p, g = t.get("prompt_per_second"), t.get("predicted_per_second")
    if p is not None:
        print(f"PROMPT_TOKS={p}")
    if g is not None:
        print(f"GEN_TOKS={g}")
except Exception:
    pass
PY
)"
  fi
  if (( rc != 0 )) && (( NEEDLE_OK == 0 )); then
    NEEDLE_NOTES="smoke_exit_${rc}"
    if systemctl --user is-failed "${UNIT}" >/dev/null 2>&1; then
      NEEDLE_NOTES="${NEEDLE_NOTES};unit_failed"
    fi
  fi
  rm -f "${log}" "${tmp}"
  : "${old_opts}"
}

gate_met() {
  local gen="$1"
  local needle_ok="$2"
  if (( needle_ok != 1 )); then
    return 1
  fi
  if [[ -z "${gen}" ]]; then
    return 1
  fi
  python3 - "${gen}" "${GATE_GEN}" <<'PY'
import sys
gen, gate = float(sys.argv[1]), float(sys.argv[2])
sys.exit(0 if gen >= gate else 1)
PY
}

append_tsv() {
  local iter="$1" cand="$2" sub="$3" knobs="$4" needle="$5" prompt="$6" gen="$7" gate="$8" notes="$9"
  ensure_tsv_header
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    "${iter}" "${cand}" "${sub}" "${knobs}" "${needle}" \
    "${prompt:-}" "${gen:-}" "${gate}" "${notes}" >>"${TSV}"
}

rollback_trial() {
  echo "Rollback → known-good long-ram…"
  restore_from_snap || {
    echo "long-ram restore failed; falling back to daily" >&2
    "${SWITCH}" daily || true
    return 1
  }
}

promote_success() {
  local knobs="$1"
  local gen="$2"
  local cand="$3"
  echo "SUCCESS: candidate ${cand} gen=${gen} knobs=${knobs}"
  OUTCOME=SUCCESS
  BEST_GEN="${gen}"
  BEST_KNOBS="${knobs}"
  BEST_CANDIDATE="${cand}"
  save_state

  # Persist winning knobs into env (already applied). Snapshot as new known-good.
  snapshot_long_ram_good

  # Update switch-context profile maps for CTK/CTV/NGL if present in knobs.
  python3 - "${ROOT_DIR}/scripts/switch-context.sh" "${knobs}" <<'PY'
import re, sys
path, knobs = sys.argv[1], sys.argv[2]
kv = {}
for part in knobs.split():
    if "=" in part:
        k, v = part.split("=", 1)
        kv[k] = v
text = open(path, encoding="utf-8").read()
changed = False

def set_profile_map(text, arr, profile, value):
    # Replace [long-ram]=... inside declare -A PROFILE_* block for that array name
    pat = rf"(declare -A {arr}=\((?:[^)]*?)\[{profile}\]=)([^)\s]*)"
    m = re.search(pat, text, flags=re.S)
    if not m:
        return text, False
    return text[: m.start(2)] + value + text[m.end(2) :], True

for key, arr in (("CTK", "PROFILE_CTK"), ("CTV", "PROFILE_CTV")):
    if key in kv:
        text, did = set_profile_map(text, arr, "long-ram", kv[key])
        changed = changed or did

# Optional: extend with NGL/THREADS/BATCH/UBATCH/FA comments via result doc only if maps absent.
if changed:
    open(path, "w", encoding="utf-8").write(text)
    print(f"Updated profile maps in {path}")
else:
    print("No PROFILE_CTK/CTV changes needed (or pattern miss); knobs kept in env + result doc")
PY

  write_result_doc
  echo "Restoring daily after SUCCESS (winning long-ram knobs remain in env snapshot / switch maps)."
  # Restore daily profile keys but keep global THREADS/BATCH/FA/NGL if those were the win —
  # switch-context daily overwrites CTX/KV/RoPE only.
  "${SWITCH}" daily
}

write_result_doc() {
  load_state
  local outcome="${OUTCOME:-NO_IMPROVEMENT}"
  local elapsed_h="?"
  if [[ -n "${STARTED_EPOCH}" ]]; then
    elapsed_h="$(python3 -c "print(round(($(date +%s)-${STARTED_EPOCH})/3600, 2))")"
  fi
  cat >"${RESULT_DOC}" <<EOF
# Autoresearch result

| Field | Value |
|---|---|
| OUTCOME | \`${outcome}\` |
| Iterations completed | ${ITERS_DONE} |
| Wall hours | ${elapsed_h} |
| Baseline gen tok/s | ${BASELINE_GEN} |
| Gate | ≥ ${GATE_GEN} + needle PASS |
| Best gen tok/s | ${BEST_GEN:-n/a} |
| Best candidate | ${BEST_CANDIDATE:-n/a} |
| Best knobs | ${BEST_KNOBS:-n/a} |
| llama.cpp pin at start | ${LLAMA_PIN_BEFORE:-?} |
| Final service profile | \`daily\` (required) |

## Notes

See \`.bench-logs/autoresearch.tsv\` for per-iteration rows.
Baseline lock: [\`docs/legacy/autoresearch-baseline.md\`](../legacy/autoresearch-baseline.md).

EOF
  if [[ "${outcome}" == "NO_IMPROVEMENT" ]]; then
    cat >>"${RESULT_DOC}" <<'EOF'
## A4 handoff (ninfer KV-pager cheap gate)

Autoresearch ended without ≥20% long-ram gen gain. Optional next step (one calendar day max):

- Scope: design notes + microbench of hot KV tiles in VRAM + warm in RAM for Qwen2 GQA — **not** GEMM vs llama.cpp.
- GO requires ≥1.5× vs frozen baseline (≥8.4 gen tok/s) on the same ~41k needle **and** needle PASS.
- Fail → write NO-GO addendum; park ninfer again; keep llama.cpp `long-ram`.
- Full ninfer runtime / replacing `llama-server` remains **unauthorized**.

Do not start A4 unless an operator explicitly schedules it after reading this result.
EOF
  fi
}

# --- candidate runners (each counts as one iteration family) ---

trial_sub() {
  # trial_sub CAND_ID SUB_LABEL KEY=VAL [KEY=VAL ...]
  local cand="$1" sub="$2"
  shift 2
  local knobs_str="$*"
  echo "=== Trial candidate=${cand} sub=${sub} knobs: ${knobs_str} ==="
  restore_from_snap
  # Ensure profile identity
  set_or_add_env CONTEXT_PROFILE long-ram
  set_or_add_env CTX 131072
  set_or_add_env KV_OFFLOAD 0
  set_or_add_env ROPE_SCALING yarn
  set_or_add_env ROPE_SCALE 4
  set_or_add_env YARN_ORIG_CTX 32768
  set_or_add_env OVERRIDE_KV "qwen2.context_length=int:131072"
  apply_knobs "$@"
  if ! restart_unit; then
    append_tsv "$((ITERS_DONE + 1))" "${cand}" "${sub}" "${knobs_str}" FAIL "" "" FAIL "load_or_ready_fail"
    rollback_trial || true
    echo "LOAD_FAIL"
    return 2
  fi
  run_needle
  local gate=FAIL needle_label=FAIL
  if (( NEEDLE_OK == 1 )); then
    needle_label=PASS
  fi
  if gate_met "${GEN_TOKS:-0}" "${NEEDLE_OK}"; then
    gate=PASS
  fi
  append_tsv "$((ITERS_DONE + 1))" "${cand}" "${sub}" "${knobs_str}" \
    "${needle_label}" "${PROMPT_TOKS}" "${GEN_TOKS}" "${gate}" "${NEEDLE_NOTES}"
  if [[ "${gate}" == "PASS" ]]; then
    echo "GATE_PASS gen=${GEN_TOKS}"
    promote_success "${knobs_str}" "${GEN_TOKS}" "${cand}"
    return 0
  fi
  # Track best among needle-PASS runs only (gate requires PASS)
  if [[ -n "${GEN_TOKS}" ]] && (( NEEDLE_OK == 1 )); then
    if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" \
      "${GEN_TOKS}" "${BEST_GEN:-0}"; then
      BEST_GEN="${GEN_TOKS}"
      BEST_KNOBS="${knobs_str}"
      BEST_CANDIDATE="${cand}"
      save_state
    fi
  fi
  rollback_trial || true
  echo "GATE_FAIL gen=${GEN_TOKS:-?} needle=${needle_label}"
  return 1
}

pick_best_of_subs() {
  # After family of subs, if any GATE_PASS already promoted; else keep best gen among PASS needles.
  true
}

_cand_done_success() {
  load_state
  [[ "${OUTCOME:-}" == "SUCCESS" ]]
}

cand1_threads() {
  if trial_sub 1 "threads6" "THREADS=6"; then return 0; fi
  if _cand_done_success; then return 0; fi
  if trial_sub 1 "threads8" "THREADS=8"; then return 0; fi
  return 1
}

cand2_batch() {
  if trial_sub 2 "batch256" "BATCH=256" "UBATCH=128"; then return 0; fi
  if _cand_done_success; then return 0; fi
  if trial_sub 2 "batch1024" "BATCH=1024" "UBATCH=512"; then return 0; fi
  return 1
}

cand3_flash() {
  if trial_sub 3 "fa_off" "FA=off"; then return 0; fi
  if _cand_done_success; then return 0; fi
  # Confirm on still wins vs baseline snapshot (already FA=on in good snap)
  if trial_sub 3 "fa_on" "FA=on"; then return 0; fi
  return 1
}

cand4_partial_ngl() {
  if trial_sub 4 "ngl20" "NGL=20"; then return 0; fi
  if _cand_done_success; then return 0; fi
  if trial_sub 4 "ngl28" "NGL=28"; then return 0; fi
  return 1
}

cand5_q4_ram() {
  if trial_sub 5 "q4_ram" "CTK=q4_0" "CTV=q4_0"; then return 0; fi
  return 1
}

cand6_llama_rebuild() {
  local llama="${HOME}/app/llama.cpp"
  local before after
  before="$(git -C "${llama}" rev-parse --short HEAD)"
  echo "Candidate 6: llama.cpp rebuild pin (before=${before})"
  systemctl --user stop "${UNIT}" || true
  set +e
  (
    set -euo pipefail
    cd "${llama}"
    git fetch --tags origin 2>&1 | tail -5
    # Prefer latest stable tag if newer than HEAD; else origin/master
    local latest
    latest="$(git describe --tags --abbrev=0 origin/master 2>/dev/null || git describe --tags --abbrev=0 2>/dev/null || true)"
    if [[ -n "${latest}" ]]; then
      echo "Checking out latest tag ${latest}"
      git checkout "${latest}"
    else
      git checkout master 2>/dev/null || git checkout main
      git pull --ff-only origin HEAD || true
    fi
    export PATH="$HOME/app/deps/usr/local/cuda-13.1/bin:${PATH}"
    export CUDAToolkit_ROOT=$HOME/app/deps/usr/local/cuda-13.1
    export LD_LIBRARY_PATH=$HOME/app/deps/usr/local/cuda-13.1/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
    cmake -S . -B build \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES=75 \
      -DCUDAToolkit_ROOT=$HOME/app/deps/usr/local/cuda-13.1
    cmake --build build -j"$(nproc)" --target llama-server
  )
  local build_rc=$?
  set +e
  after="$(git -C "${llama}" rev-parse --short HEAD 2>/dev/null || echo broken)"
  if (( build_rc != 0 )); then
    append_tsv "$((ITERS_DONE + 1))" "6" "rebuild" "pin=${after}" FAIL "" "" FAIL "build_fail"
    echo "Build failed; restoring previous pin ${before}"
    git -C "${llama}" checkout "${before}" || true
    (
      export PATH="$HOME/app/deps/usr/local/cuda-13.1/bin:${PATH}"
      export CUDAToolkit_ROOT=$HOME/app/deps/usr/local/cuda-13.1
      cmake -S "${llama}" -B "${llama}/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCUDAToolkit_ROOT=$HOME/app/deps/usr/local/cuda-13.1
      cmake --build "${llama}/build" -j"$(nproc)" --target llama-server
    ) || true
    restore_from_snap || "${SWITCH}" daily || true
    return 1
  fi
  # Bench stock long-ram on new binary
  restore_from_snap
  if ! restart_unit; then
    append_tsv "$((ITERS_DONE + 1))" "6" "rebuild" "pin=${after}" FAIL "" "" FAIL "ready_fail_after_rebuild"
    git -C "${llama}" checkout "${before}" || true
    cmake --build "${llama}/build" -j"$(nproc)" --target llama-server || true
    restore_from_snap || "${SWITCH}" daily || true
    return 1
  fi
  run_needle
  local gate=FAIL needle_label=FAIL
  (( NEEDLE_OK == 1 )) && needle_label=PASS
  gate_met "${GEN_TOKS:-0}" "${NEEDLE_OK}" && gate=PASS
  append_tsv "$((ITERS_DONE + 1))" "6" "rebuild" "llama_pin=${after}" \
    "${needle_label}" "${PROMPT_TOKS}" "${GEN_TOKS}" "${gate}" "before=${before}"
  if [[ "${gate}" == "PASS" ]]; then
    promote_success "llama_pin=${after}" "${GEN_TOKS}" "6"
    return 0
  fi
  # Rollback pin if not better than baseline meaningfully — plan: rollback if ≤baseline
  local keep=0
  if [[ -n "${GEN_TOKS}" ]] && (( NEEDLE_OK == 1 )); then
    if python3 -c "import sys; sys.exit(0 if float(sys.argv[1]) > float(sys.argv[2]) else 1)" \
      "${GEN_TOKS}" "${BASELINE_GEN}"; then
      keep=1
    fi
  fi
  if (( keep == 0 )); then
    echo "Rebuild did not beat baseline; restoring pin ${before}"
    systemctl --user stop "${UNIT}" || true
    git -C "${llama}" checkout "${before}"
    (
      export PATH="$HOME/app/deps/usr/local/cuda-13.1/bin:${PATH}"
      export CUDAToolkit_ROOT=$HOME/app/deps/usr/local/cuda-13.1
      cmake -S "${llama}" -B "${llama}/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCUDAToolkit_ROOT=$HOME/app/deps/usr/local/cuda-13.1
      cmake --build "${llama}/build" -j"$(nproc)" --target llama-server
    ) || true
  else
    BEST_GEN="${GEN_TOKS}"
    BEST_KNOBS="llama_pin=${after}"
    BEST_CANDIDATE=6
    save_state
  fi
  restore_from_snap || true
  return 1
}

cand7_q5_kv() {
  if trial_sub 7 "q5_0" "CTK=q5_0" "CTV=q5_0"; then return 0; fi
  return 1
}

cand8_document() {
  echo "Candidate 8: document-only capacity trade (no CTX cut; no silent win)."
  append_tsv "$((ITERS_DONE + 1))" "8" "doc" "keep_128k_q8_accept_no_gain" SKIP "" "" FAIL \
    "document_only;do_not_cut_CTX"
  cat >>"${RESULT_DOC}.partial" <<'EOF' 2>/dev/null || true
EOF
  # Leave a note in the TSV/notes; final result doc written on finish.
  echo "No knob change. 128k Q8 RAM remains the long-ram ceiling without a gen win."
  return 1
}

run_candidate() {
  local n="$1"
  set +e
  case "${n}" in
    1) cand1_threads ;;
    2) cand2_batch ;;
    3) cand3_flash ;;
    4) cand4_partial_ngl ;;
    5) cand5_q4_ram ;;
    6) cand6_llama_rebuild ;;
    7) cand7_q5_kv ;;
    8) cand8_document ;;
    *)
      echo "Unknown candidate ${n}" >&2
      set -e
      return 2
      ;;
  esac
  local rc=$?
  set +e
  return "${rc}"
}

cmd_next() {
  init_run_if_needed
  load_state
  if [[ -n "${OUTCOME}" ]]; then
    echo "Already finished with OUTCOME=${OUTCOME}. Use reset to re-run."
    cmd_status
    return 0
  fi
  if budget_exhausted; then
    echo "Budget exhausted (iters=${ITERS_DONE} or wall clock)."
    OUTCOME=NO_IMPROVEMENT
    save_state
    write_result_doc
    "${SWITCH}" daily
    return 0
  fi
  if (( NEXT_CANDIDATE > 8 )); then
    OUTCOME=NO_IMPROVEMENT
    save_state
    write_result_doc
    "${SWITCH}" daily
    echo "Queue empty → NO_IMPROVEMENT; restored daily."
    return 0
  fi

  local cand="${NEXT_CANDIDATE}"
  local rc=0
  echo "Running candidate ${cand} (iters_done=${ITERS_DONE})…"
  set +e
  run_candidate "${cand}"
  rc=$?
  set +e
  load_state
  ITERS_DONE=$((ITERS_DONE + 1))
  NEXT_CANDIDATE=$((cand + 1))
  save_state
  echo "Candidate ${cand} finished rc=${rc}; ITERS_DONE=${ITERS_DONE} NEXT=${NEXT_CANDIDATE} OUTCOME=${OUTCOME:-pending}"

  if [[ "${OUTCOME}" == "SUCCESS" ]]; then
    echo "STOP: SUCCESS on candidate ${cand}"
    set -e
    return 0
  fi

  if (( NEXT_CANDIDATE > 8 )) || budget_exhausted; then
    OUTCOME=NO_IMPROVEMENT
    save_state
    write_result_doc
    "${SWITCH}" daily
    echo "STOP: NO_IMPROVEMENT; restored daily."
    set -e
    return 0
  fi

  # Between candidates restore daily (never leave a failed experimental profile).
  echo "Candidate ${cand} done (rc=${rc}). Restoring daily until next tick."
  "${SWITCH}" daily
  echo "NEXT_CANDIDATE=${NEXT_CANDIDATE} ITERS_DONE=${ITERS_DONE}"
  set -e
}

cmd_status() {
  load_state
  echo "STATE: NEXT=${NEXT_CANDIDATE:-1} ITERS=${ITERS_DONE:-0} OUTCOME=${OUTCOME:-pending} BEST_GEN=${BEST_GEN:-0} BEST=${BEST_KNOBS:-}"
  if [[ -n "${STARTED_EPOCH}" ]]; then
    echo "STARTED_EPOCH=${STARTED_EPOCH} elapsed_h=$(python3 -c "print(round(($(date +%s)-${STARTED_EPOCH})/3600, 3))")"
  fi
  echo "--- env ---"
  "${SWITCH}" status 2>&1 | head -12
  if [[ -f "${TSV}" ]]; then
    echo "--- tsv (tail) ---"
    tail -n 12 "${TSV}"
  fi
}

cmd_reset() {
  rm -f "${STATE}" "${SNAP}"
  # Keep TSV history but archive
  if [[ -f "${TSV}" ]]; then
    mv "${TSV}" "${TSV}.bak.$(date +%s)"
  fi
  echo "Reset state/snapshot. TSV archived if present."
}

cmd_finish() {
  load_state
  if [[ -z "${OUTCOME}" ]]; then
    if (( ITERS_DONE > 0 )) || [[ -n "${STARTED_EPOCH}" ]]; then
      OUTCOME=NO_IMPROVEMENT
      save_state
    fi
  fi
  if [[ -n "${OUTCOME}" ]]; then
    write_result_doc
  fi
  "${SWITCH}" daily
  echo "Finished. OUTCOME=${OUTCOME:-none}. Service → daily."
}

cmd_replay_baseline() {
  echo "Replay baseline long-ram needle (~${NEEDLE_TOKENS} tokens)…"
  "${SWITCH}" long-ram
  snapshot_long_ram_good
  run_needle
  echo "REPLAY needle_ok=${NEEDLE_OK} prompt_tok/s=${PROMPT_TOKS:-?} gen_tok/s=${GEN_TOKS:-?}"
  append_tsv 0 "baseline" "replay" "stock_long_ram" \
    "$([[ ${NEEDLE_OK} -eq 1 ]] && echo PASS || echo FAIL)" \
    "${PROMPT_TOKS}" "${GEN_TOKS}" "info" "replay-baseline"
  "${SWITCH}" daily
  echo "Restored daily after replay."
}

cmd_restore_daily() {
  "${SWITCH}" daily
}

cmd_restore_long_ram() {
  restore_from_snap
}

main() {
  if [[ $# -lt 1 ]]; then
    usage >&2
    exit 1
  fi
  case "$1" in
    next) cmd_next ;;
    status) cmd_status ;;
    reset) cmd_reset ;;
    finish) cmd_finish ;;
    replay-baseline) cmd_replay_baseline ;;
    restore-daily) cmd_restore_daily ;;
    restore-long-ram) cmd_restore_long_ram ;;
    -h|--help|help) usage ;;
    *)
      usage >&2
      exit 1
      ;;
  esac
}

main "$@"
