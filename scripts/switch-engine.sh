#!/usr/bin/env bash
# Serialized GPU handoff between infer, Strata, SGLang and managed local models.
# SGLang retains vision capability; only text/tools are qualified.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
: "${INFER_DATA_DIR:?Set INFER_DATA_DIR to the shared absolute data directory}"
case "${INFER_DATA_DIR}" in /*) ;; *) echo "INFER_DATA_DIR must be absolute" >&2; exit 1 ;; esac
manager_data_dir=""
while IFS= read -r entry; do
  case "${entry}" in INFER_DATA_DIR=*) manager_data_dir="${entry#INFER_DATA_DIR=}" ;; esac
done < <(systemctl --user show-environment)
case "${manager_data_dir}" in /*) ;; *) echo "systemd user manager must define an absolute INFER_DATA_DIR" >&2; exit 1 ;; esac
data_root="$(realpath -e -- "${INFER_DATA_DIR}")"
manager_data_root="$(realpath -e -- "${manager_data_dir}")"
if [[ "${data_root}" != "${manager_data_root}" || ! -d "${data_root}" ]]; then
  echo "INFER_DATA_DIR differs from the systemd user manager data directory" >&2
  exit 1
fi
INFER_DATA_DIR="${data_root}"
export INFER_DATA_DIR
UNIT="${UNIT:-infer-qwen.service}"
STRATA_UNIT="${STRATA_UNIT:-strata-flash.service}"
IQ3_UNIT=strata-iq3.service
LOCAL_UNIT=picker-local.service
Q2_PRESET=Qwen3.8-Flash-Q2_0-128K
IQ3_PRESET=Qwen3.8-Flash-IQ3_XXS-128K
SGLANG_UNIT="${SGLANG_UNIT:-sglang-quality.service}"
SGLANG_CONFIG="${SGLANG_CONFIG:-$HOME/.config/strata/sglang-quality.json}"
SGLANG_CAMPAIGN_POINTER="${SGLANG_CAMPAIGN_POINTER:-$HOME/.config/strata/sglang-quality-campaign.json}"
QUALITY_RUNTIME="${QUALITY_RUNTIME:-${SCRIPT_DIR}/quality-runtime.py}"
STATE_FILE="${ENGINE_STATE_FILE:-${ROOT_DIR}/.engine-state}"
UPSTREAM_HEALTH="${UPSTREAM_HEALTH:-http://127.0.0.1:8080/health}"
WAIT_S="${ENGINE_WAIT_S:-240}"

# Machine-readable progress for context-router (stdout). Humans still get
# the echo lines; the router keys off "stage=…".
emit_stage() {
  local stage="$1"
  PICKER_PHASE="${stage}"
  local detail="${2:-}"
  if [[ -n "${detail}" ]]; then
    printf 'stage=%s detail=%s\n' "${stage}" "${detail}"
  else
    printf 'stage=%s\n' "${stage}"
  fi
}

# systemd user units often have a minimal PATH without ~/.local/bin, which is
# where the strata CLI is installed. Resolve to an absolute executable and keep
# ~/.local/bin on PATH for any child tools strata itself may invoke.
resolve_strata_bin() {
  local candidates=()
  local c real
  if [[ -n "${STRATA_BIN:-}" ]]; then
    candidates+=("${STRATA_BIN}")
  fi
  if command -v strata >/dev/null 2>&1; then
    candidates+=("$(command -v strata)")
  fi
  candidates+=(
    "${HOME}/.local/bin/strata"
    "${HOME}/.local/share/strata/terminal/current/bin/strata"
  )
  for c in "${candidates[@]}"; do
    [[ -n "${c}" ]] || continue
    if [[ -x "${c}" ]]; then
      real="$(readlink -f "${c}" 2>/dev/null || printf '%s' "${c}")"
      printf '%s' "${real}"
      return 0
    fi
  done
  return 1
}

# Prepend before resolve so `command -v strata` can succeed when only PATH was wrong.
export PATH="${HOME}/.local/bin:${PATH}"
if _strata_resolved="$(resolve_strata_bin)"; then
  STRATA_BIN="${_strata_resolved}"
else
  STRATA_BIN="${STRATA_BIN:-strata}"
fi
unset -f resolve_strata_bin
unset _strata_resolved

usage() {
  cat <<EOF
Usage: $(basename "$0") <command> [args]

  status                 Print live engine=infer|strata|sglang|local|none and last selection
  list                   Show available Strata presets this script will accept
  infer                  Stop Strata (if any) and start ${UNIT}
  strata [preset]        Stop ${UNIT} and launch Strata (default: ${IQ3_PRESET})
  sglang                 Explicitly select/recover the measured SGLang service
  sglang-request         Select SGLang without recovering an unavailable selection
  sglang-preflight       Validate live SGLang identity/context without switching
  local <model-id>       Select a cataloged local model under the retained picker lease

Presets (on this machine):
  Coder128                     Flash-Next coder IQ1_M · 128k
  Qwen3.8-Flash-Q2_0-128K      Q2_0 · 131072 · int8 · GPU vision · 3 slots (fallback)
  Qwen3.8-Flash-IQ3_XXS-128K   IQ3_XXS · 131072 · int8 · GPU vision · 3 slots (default)

SGLang quality: 131072 logical tokens, one slot, text/tools qualified.
Vision weights/capability are retained; image requests are not blocked, but
vision is unqualified. Boot preference is systemd user-unit enablement.
The SGLang unit/config must be installed by the guarded production controller.

Disruptive: frees :8080 and restarts the other engine (~30–120s). The :8090
router stays up. Live OMP / Cursor sessions against the old brain will drop.

The router requires the existing LAN bearer before any switch or metadata.
Caller credentials, OMP provider settings and defaults are never rewritten.
EOF
}

strata_unit_exists() {
  systemctl --user cat "${STRATA_UNIT}" >/dev/null 2>&1
}

stop_strata_unit() {
  if systemctl --user cat "${IQ3_UNIT}" >/dev/null 2>&1; then
    systemctl --user stop "${IQ3_UNIT}" || return 1
  fi
  if strata_unit_exists; then
    systemctl --user stop "${STRATA_UNIT}"
  fi
}

sglang_running() {
  systemctl --user is-active --quiet "${SGLANG_UNIT}" &&
    [[ "$(systemctl --user show "${SGLANG_UNIT}" -p SubState --value)" == "running" ]]
}

# Missing units may return LSB code 4. An unavailable user manager, or a
# permanent service masquerading as the transient launcher, is not "inactive".
local_unit_state() {
  local fields rc=0 line load='' active='' sub='' transient=''
  fields="$(systemctl --user show --all "${LOCAL_UNIT}" -p LoadState -p ActiveState -p SubState -p Transient)" || rc=$?
  while IFS= read -r line; do
    case "${line}" in
      LoadState=*) load="${line#*=}" ;;
      ActiveState=*) active="${line#*=}" ;;
      SubState=*) sub="${line#*=}" ;;
      Transient=*) transient="${line#*=}" ;;
    esac
  done <<<"${fields}"
  if [[ "${load}:${active}" == not-found:inactive && ( ${rc} == 0 || ${rc} == 4 ) ]]; then
    echo inactive
  elif [[ ${rc} == 0 && "${load}:${transient}" == loaded:yes ]]; then
    case "${active}:${sub}" in
      active:running) echo running ;;
      inactive:dead) echo inactive ;;
      failed:failed) echo failed ;;
      *) echo busy ;;
    esac
  else
    return 1
  fi
}

stop_outgoing_local() {
  local state invocation
  state="$(local_unit_state)" || return 1
  case "${state}" in
    inactive) return 0 ;;
    failed)
      invocation="$(<"${PICKER_TX}/failed-local-invocation")" || return 1
      [[ "${invocation}" =~ ^[0-9a-f]{32}$ &&
         "${invocation}" == "$(systemctl --user show "${LOCAL_UNIT}" -p InvocationID --value)" ]] || return 1
      systemctl --user reset-failed "${LOCAL_UNIT}" && [[ "$(local_unit_state)" == inactive ]] ;;
    running)
      emit_stage stopping_local "releasing the verified local service"
      PICKER_TX="${PICKER_TX}" python3 -B "${SCRIPT_DIR}/picker-local.py" stop ;;
    *) return 1 ;;
  esac
}

register_sglang_transition() {
  [[ -z "${STRATA_UNIT_BOOTSTRAP:-}" ]] || return 0
  if [[ ! -e "${SGLANG_CAMPAIGN_POINTER}" && ! -L "${SGLANG_CAMPAIGN_POINTER}" ]]; then
    # No pointer is not authorization. Only a fully accepted, disarmed picker
    # archive can authorize a new operator transition. Never reset its baseline.
    [[ -z "${PICKER_TX:-}" ]] || return 1
    PICKER_TX="$(mktemp -d "/run/user/$(id -u)/stock-picker-XXXXXXXX")" || return 1
    PICKER_TARGET="$1"
    trap finish_picker EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    case "$1" in
      local) PICKER_TARGET="$2"; touch "${PICKER_TX}/local-target" || return 1 ;;
      strata)
        if [[ "${2:-}" == "${Q2_PRESET}" ]]; then PICKER_TARGET=q2; fi
        if [[ "${2:-}" == "${IQ3_PRESET}" ]]; then PICKER_TARGET=iq3; fi ;;
    esac
    python3 -B "${QUALITY_RUNTIME}" picker-monitor --tx "${PICKER_TX}" --target "${PICKER_TARGET}" &
    PICKER_MONITOR=$!
    local deadline=$((SECONDS+30))
    until [[ -s "${PICKER_TX}/heartbeat.json" ]]; do
      kill -0 "${PICKER_MONITOR}" && (( SECONDS < deadline )) || return 1
      sleep .1
    done
    python3 -B "${QUALITY_RUNTIME}" picker-outgoing --tx "${PICKER_TX}" --target "${PICKER_TARGET}" || return 1
    stop_outgoing_local || return 1
    return 0
  fi
  # The legacy armed controllers know only Q2 and SC4.
  [[ "$1" != local && "${2:-}" != "${IQ3_PRESET}" && "$(local_unit_state)" == inactive ]] || return 1
  [[ -f "${SGLANG_CAMPAIGN_POINTER}" && ! -L "${SGLANG_CAMPAIGN_POINTER}" ]] || return 1
  local root
  root="$(python3 - "${SGLANG_CAMPAIGN_POINTER}" <<'PY'
import hashlib, json, pathlib, sys
pointer_bytes = pathlib.Path(sys.argv[1]).read_bytes()
pointer = json.loads(pointer_bytes)
root = pathlib.Path(pointer["run_root"])
if not root.is_absolute() or not pointer.get("campaign_id"):
    raise SystemExit("invalid campaign pointer; handoff denied")
campaign = json.loads((root / "campaign.json").read_text())
if campaign.get("production_campaign_pointer_sha256") != hashlib.sha256(pointer_bytes).hexdigest():
    raise SystemExit("campaign pointer digest mismatch; handoff denied")
if campaign.get("campaign_id") != pointer["campaign_id"]:
    raise SystemExit("campaign identity mismatch; handoff denied")
mode = campaign["mode"]
if mode == "armed":
    print(root)
else:
    raise SystemExit("campaign restoration in progress; handoff denied")
PY
  )" || return 1
  if [[ -n "${root}" ]]; then
    HANDOFF_ROOT="${root}"
    python3 -B "${root}/controller.py" transition --run-root "${root}" --target "$1"
  fi
}

stop_sglang() {
  if systemctl --user cat "${SGLANG_UNIT}" >/dev/null 2>&1; then
    systemctl --user stop "${SGLANG_UNIT}" || return 1
  fi
}

sglang_preflight() {
  sglang_running &&
    python3 "${QUALITY_RUNTIME}" sglang-preflight --config "${SGLANG_CONFIG}"
}

start_sglang() {
  python3 "${QUALITY_RUNTIME}" sglang-validate-config --config "${SGLANG_CONFIG}" || return 1
  register_sglang_transition sglang || return 1
  stop_sglang || return 1
  stop_strata_unit || return 1
  stop_strata || return 1
  stop_infer || return 1
  wait_port_quiet || return 1
  write_state sglang "" || return 1
  emit_stage launching_sglang "loading measured SGLang runtime"
  if systemctl --user start "${SGLANG_UNIT}" && sglang_preflight; then
    write_state sglang ""
    emit_stage ready "engine=sglang"
    return 0
  fi
  emit_stage failed "SGLang failed; explicit operator action required"
  return 1
}

cmd_local() {
  [[ $# == 1 && -n "$1" && ! -e "${SGLANG_CAMPAIGN_POINTER}" && ! -L "${SGLANG_CAMPAIGN_POINTER}" ]] || return 1
  local id="$1"
  register_sglang_transition local "${id}" || return 1
  stop_sglang || return 1
  stop_strata_unit || return 1
  stop_strata || return 1
  stop_infer || return 1
  wait_port_quiet || return 1
  # Deny request-driven selection even if the service dies before it binds.
  # LOCAL_INVOCATION is published only after the monitor's terminal sample.
  write_state local "${id}" || return 1
  emit_stage launching_local "loading ${id}"
  PICKER_TX="${PICKER_TX}" python3 -B "${SCRIPT_DIR}/picker-local.py" start "${id}"
}

select_sglang_for_request() {
  python3 "${QUALITY_RUNTIME}" sglang-validate-config --config "${SGLANG_CONFIG}" || return 1
  if sglang_running; then
    sglang_preflight
    return
  fi
  local active
  active="$(systemctl --user show "${SGLANG_UNIT}" -p ActiveState --value)" || return 1
  if [[ "$(read_state_engine)" == "sglang" || "${active}" != "inactive" ]]; then
    echo "selected SGLang unavailable; no request-driven recovery" >&2
    return 1
  fi
  # A request may select from another engine, but never recover/replay.
  register_sglang_transition sglang || return 1
  stop_strata_unit || return 1
  stop_strata || return 1
  stop_infer || return 1
  wait_port_quiet || return 1
  write_state sglang ""
  systemctl --user start "${SGLANG_UNIT}" && sglang_preflight
}

write_state() {
  local engine="$1"
  local preset="${2:-}"
  local tmp
  umask 077
  mkdir -p "$(dirname "${STATE_FILE}")" || return 1
  tmp="$(mktemp "${STATE_FILE}.XXXXXX")" || return 1
  {
    echo "ENGINE=${engine}"
    echo "STRATA_PRESET=${preset}"
    echo "UPDATED_AT=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    if [[ "${engine}" == local ]]; then
      printf 'LOCAL_BOOT_ID=%s\nLOCAL_TRANSACTION=%s\n' "$(< /proc/sys/kernel/random/boot_id)" "${PICKER_TX##*/}"
      if [[ -n "${3:-}" ]]; then printf 'LOCAL_INVOCATION=%s\n' "$3"; fi
    fi
  } >"${tmp}" || { rm -f -- "${tmp}"; return 1; }
  mv -f "${tmp}" "${STATE_FILE}"
}

read_state_engine() {
  if [[ -f "${STATE_FILE}" ]]; then
    grep -E '^[[:space:]]*ENGINE=' "${STATE_FILE}" | head -n1 | cut -d= -f2- || true
  fi
}

read_state_preset() {
  if [[ -f "${STATE_FILE}" ]]; then
    grep -E '^[[:space:]]*STRATA_PRESET=' "${STATE_FILE}" | head -n1 | cut -d= -f2- || true
  fi
}

strata_running() {
  # `strata launch --status` prints a human line when nothing is running.
  local out
  out="$("${STRATA_BIN}" launch --status 2>/dev/null)" || return 1
  if [[ -z "${out}" ]]; then
    return 1
  fi
  if echo "${out}" | grep -qiE 'nothing.*(running|from)|not running|no .*running'; then
    return 1
  fi
  return 0
}

infer_running() {
  systemctl --user is-active --quiet "${UNIT}"
}

wait_health() {
  # Fast early polls (Strata often becomes ready abruptly after a long load).
  local deadline=$((SECONDS + WAIT_S))
  local elapsed=0
  local sleep_s
  while (( SECONDS < deadline )); do
    if curl -fsS -o /dev/null --max-time 1 "${UPSTREAM_HEALTH}" 2>/dev/null; then
      return 0
    fi
    elapsed=$((WAIT_S - (deadline - SECONDS)))
    if (( elapsed < 20 )); then
      sleep_s=0.25
    elif (( elapsed < 60 )); then
      sleep_s=0.5
    else
      sleep_s=1
    fi
    sleep "${sleep_s}"
  done
  return 1
}

wait_port_quiet() {
  if [[ -n "${PICKER_TX:-}" ]]; then
    python3 -B "${QUALITY_RUNTIME}" picker-settle --tx "${PICKER_TX}" --target "${PICKER_TARGET}"
    return
  fi
  if [[ -n "${HANDOFF_ROOT:-}" ]]; then
    python3 -B "${HANDOFF_ROOT}/controller.py" settle --run-root "${HANDOFF_ROOT}"
    return
  fi
  local deadline=$((SECONDS + 90)) listeners gpu
  while (( SECONDS < deadline )); do
    listeners="$(ss -H -ltn '( sport = :8080 or sport = :18080 )')" || return 1
    gpu="$(nvidia-smi --id=0 --query-compute-apps=pid --format=csv,noheader,nounits)" || return 1
    if [[ -z "${listeners}" && -z "${gpu}" ]]; then
      return 0
    fi
    sleep 0.5
  done
  echo "handoff blocked: :8080 or GPU compute ownership did not release" >&2
  return 1
}


stop_strata() {
  if strata_running; then
    emit_stage stopping_strata "stopping Strata"
    echo "stopping Strata…"
    "${STRATA_BIN}" launch --stop --yes || return 1
  fi
}

stop_infer() {
  emit_stage stopping_infer "stopping ${UNIT}"
  systemctl --user stop "${UNIT}"
}

detect_engine() {
  if [[ "$(read_state_engine)" == local ]]; then
    local invocation
    invocation="$(systemctl --user show "${LOCAL_UNIT}" -p InvocationID --value)" || invocation=""
    if [[ "${invocation}" =~ ^[0-9a-f]{32}$ && "$(local_unit_state)" == running ]] &&
       grep -Fqx "LOCAL_INVOCATION=${invocation}" "${STATE_FILE}"; then echo local; else echo none; fi
  elif sglang_running; then
    echo sglang
  elif strata_running; then
    echo strata
  elif infer_running; then
    echo infer
  else
    echo none
  fi
}

cmd_status() {
  local eng preset live_status live_name
  eng="$(detect_engine)"
  preset="$(read_state_preset)"
  if [[ "${eng}" == "strata" && -z "${preset}" ]]; then
    live_status="$("${STRATA_BIN}" launch --status 2>/dev/null || true)"
    live_name="$(printf '%s\n' "${live_status}" | head -n1 | cut -d: -f1 | tr -d '[:space:]')"
    if [[ -n "${live_name}" ]]; then
      preset="${live_name}"
    fi
  fi
  if [[ "${eng}" != "strata" && "${eng}" != local ]]; then
    preset=""
  fi
  printf 'engine=%s\n' "${eng}"
  printf 'selected_engine=%s\n' "$(read_state_engine)"
  printf 'selected_strata_preset=%s\n' "$(read_state_preset)"
  if [[ -n "${preset}" ]]; then
    printf 'strata_preset=%s\n' "${preset}"
  fi
  printf 'infer_unit=%s\n' "$(systemctl --user is-active "${UNIT}" 2>/dev/null || true)"
  printf 'infer_enabled=%s\n' "$(systemctl --user is-enabled "${UNIT}" 2>/dev/null || true)"
  if strata_unit_exists; then
    printf 'strata_unit=%s\n' "$(systemctl --user is-active "${STRATA_UNIT}" 2>/dev/null || true)"
    printf 'strata_enabled=%s\n' "$(systemctl --user is-enabled "${STRATA_UNIT}" 2>/dev/null || true)"
  fi
  if strata_running; then
    printf 'strata_status=running\n'
  else
    printf 'strata_status=stopped\n'
  fi
}

cmd_list() {
  cat <<EOF
Coder128
${Q2_PRESET}
${IQ3_PRESET}
EOF
}

is_known_strata_preset() {
  case "$1" in
    Coder128|"${Q2_PRESET}"|"${IQ3_PRESET}") return 0 ;;
    *) return 1 ;;
  esac
}

cmd_infer() {
  "${SCRIPT_DIR}/switch-context.sh" --validate daily >/dev/null || return 1
  register_sglang_transition infer || return 1
  stop_sglang || return 1
  local cur
  cur="$(detect_engine)"
  if [[ "${cur}" == "infer" ]]; then
    write_state infer ""
    stop_strata_unit || return 1
    emit_stage ready "already on infer"
    echo "already on infer (${UNIT} active)"
    return 0
  fi
  # Cancel even activating/restarting native units before reclaiming the GPU.
  stop_strata_unit || return 1
  stop_strata || return 1
  wait_port_quiet || return 1
  emit_stage starting_infer "starting ${UNIT}"
  echo "starting ${UNIT}…"
  systemctl --user start "${UNIT}" || return 1
  emit_stage waiting_healthy "waiting for infer /health (usually 10–40s)"
  if ! wait_health; then
    echo "infer started but ${UPSTREAM_HEALTH} not ready within ${WAIT_S}s" >&2
    write_state infer ""
    emit_stage failed "infer /health timeout after ${WAIT_S}s"
    return 1
  fi
  write_state infer ""
  emit_stage ready "engine=infer"
  echo "engine=infer ready"
}

restore_infer_after_strata_fail() {
  [[ -z "${PICKER_TX:-}" && -z "${HANDOFF_ROOT:-}" && ! -f "${SGLANG_CAMPAIGN_POINTER}" ]] || return 1
  # Never substitute infer for a failed Q2 fallback bootstrap.
  [[ -z "${STRATA_UNIT_BOOTSTRAP:-}" ]] || return 1
  echo "Strata handoff failed — restoring ${UNIT}…" >&2
  emit_stage restoring_infer "Strata failed; restarting ${UNIT}"
  stop_sglang || return 1
  stop_strata_unit || return 1
  stop_strata || return 1
  wait_port_quiet || return 1
  systemctl --user start "${UNIT}" || return 1
  if wait_health; then
    write_state infer ""
    echo "restored engine=infer after Strata failure" >&2
    return 0
  fi
  echo "could not restore infer after Strata failure" >&2
  return 1
}

cmd_strata() {
  local preset="$1"
  if [[ ! -x "${STRATA_BIN}" ]]; then
    echo "strata CLI not found (${STRATA_BIN})" >&2
    echo "hint: install strata or set STRATA_BIN to the absolute CLI path" >&2
    emit_stage failed "strata CLI not found"
    return 1
  fi
  if ! is_known_strata_preset "${preset}"; then
    echo "unknown Strata preset: ${preset}" >&2
    echo "known:" >&2
    cmd_list >&2
    emit_stage failed "unknown preset ${preset}"
    return 1
  fi
  local preset_file
  case "${preset}" in
    "${Q2_PRESET}") preset_file="${HOME}/.config/strata/launch-presets/qwen3-8-flash-q2_0-128k.json" ;;
    "${IQ3_PRESET}") preset_file="${HOME}/.config/strata/launch-presets/qwen3-8-flash-iq3_xxs-128k.json" ;;
    Coder128) preset_file="${HOME}/.config/strata/launch-presets/coder128.json" ;;
  esac
  [[ -s "${preset_file}" ]] || return 1
  register_sglang_transition strata "${preset}" || return 1
  stop_sglang || return 1

  # Both selectable Flash profiles must launch inside their own systemd cgroup.
  local native_unit=""
  if [[ "${preset}" == "${Q2_PRESET}" ]] && strata_unit_exists; then native_unit="${STRATA_UNIT}"; fi
  if [[ "${preset}" == "${IQ3_PRESET}" ]]; then native_unit="${IQ3_UNIT}"; fi
  if [[ -z "${STRATA_UNIT_BOOTSTRAP:-}" && -n "${native_unit}" ]]; then
    stop_infer || return 1
    stop_strata_unit || return 1
    stop_strata || return 1
    wait_port_quiet || return 1
    # Admit the Q2 fallback unit only after a guarded explicit return from local.
    if [[ "${native_unit}" == "${STRATA_UNIT}" && "$(read_state_engine)" == local ]]; then
      write_state strata "${preset}" || return 1
    fi
    emit_stage launching_strata "starting ${native_unit} (${preset})"
    if [[ "${preset}" == "${IQ3_PRESET}" ]]; then write_state strata "${preset}" || return 1; fi
    if ! systemctl --user start "${native_unit}"; then
      emit_stage failed "${native_unit} start failed"
      return 1
    fi
    if [[ "${preset}" == "${IQ3_PRESET}" ]]; then
      emit_stage waiting_healthy "verifying IQ3 model, slots and warm answer"
      return 0  # picker-incoming and the monitor finish this transaction below.
    fi
    # Require a live HTTP listener before the transaction's authenticated warm proof.
    emit_stage waiting_healthy "confirming Strata /health"
    if ! wait_health; then
      echo "Strata unit started but ${UPSTREAM_HEALTH} not ready within ${WAIT_S}s" >&2
      emit_stage failed "Strata /health timeout after ${WAIT_S}s"
      return 1
    fi
    if [[ -n "${HANDOFF_ROOT:-}" ]]; then
      python3 -B "${HANDOFF_ROOT}/controller.py" q2-ready --run-root "${HANDOFF_ROOT}" || return 1
    fi
    write_state strata "${preset}"
    emit_stage ready "engine=strata preset=${preset}"
    echo "engine=strata preset=${preset} ready"
    return 0
  fi

  local cur
  cur="$(detect_engine)"
  if [[ "${cur}" == "strata" && "$(read_state_preset)" == "${preset}" ]]; then
    emit_stage waiting_healthy "checking existing Strata /health"
    if wait_health; then
      emit_stage ready "already on strata preset=${preset}"
      echo "already on strata preset=${preset}"
      return 0
    fi
  fi

  stop_infer || return 1
  # Clear the native units before launching a different preset (Q2's ExecStop stops Strata).
  if [[ "${preset}" != "${Q2_PRESET}" ]]; then
    stop_strata_unit || return 1
  fi
  stop_strata || return 1
  wait_port_quiet || return 1
  emit_stage launching_strata "loading ${preset} (~30–120s model load)"
  echo "launching Strata preset=${preset}…"
  # --no-tui returns after serve is up; --yes skips prompts.
  # Default access=lan binds 0.0.0.0 (LAN + Tailscale). Strata requires an API
  # key when shared beyond localhost — keep a fixed key so remote OMP / clients
  # can use Authorization: Bearer local (same convention as llama-server).
  # Override: STRATA_ACCESS=local|lan|tailscale  STRATA_API_KEY=...
  STRATA_ACCESS="${STRATA_ACCESS:-lan}"
  STRATA_API_KEY="${STRATA_API_KEY:-local}"
  launch_args=(
    --preset "${preset}"
    --no-tui
    --yes
    --access "${STRATA_ACCESS}"
    --port 8080
    --tune skip
  )
  if [[ "${STRATA_ACCESS}" != "local" ]]; then
    export STRATA_API_KEY
    launch_args+=(--api-key-env STRATA_API_KEY)
  fi
  if ! "${STRATA_BIN}" launch "${launch_args[@]}"; then
    echo "strata launch failed for preset=${preset}" >&2
    restore_infer_after_strata_fail || true
    emit_stage failed "strata launch failed"
    return 1
  fi
  emit_stage waiting_healthy "waiting for Strata /health"
  if ! wait_health; then
    echo "Strata launched but ${UPSTREAM_HEALTH} not ready within ${WAIT_S}s" >&2
    restore_infer_after_strata_fail || true
    emit_stage failed "Strata /health timeout after ${WAIT_S}s"
    return 1
  fi
  write_state strata "${preset}"
  emit_stage ready "engine=strata preset=${preset}"
  echo "engine=strata preset=${preset} ready"
}

main() {
  local leased=0
  if [[ "${1:-}" == "--switch-lease" ]]; then
    leased=1
    shift
  fi
  local cmd="${1:-}"
  shift || true
  if [[ -n "${STRATA_UNIT_BOOTSTRAP:-}" ]]; then
    # Only the fallback unit's explicitly named Q2 launch may skip the outer locks.
    [[ "${STRATA_UNIT_BOOTSTRAP}" == 1 && "${cmd}" == strata && "${1:-}" == "${Q2_PRESET}" ]] || return 1
    # A manual unit start must not override IQ3 or this boot's local selection.
    if systemctl --user is-active --quiet "${IQ3_UNIT}"; then return 1; fi
    [[ "$(local_unit_state)" == inactive ]] || return 1
    if [[ "$(read_state_engine)" == local ]] &&
       grep -Fqx "LOCAL_BOOT_ID=$(< /proc/sys/kernel/random/boot_id)" "${STATE_FILE}"; then return 1; fi
    local marker
    for marker in "/run/user/$(id -u)"/stock-picker-*/local-target; do
      [[ ! -e "${marker}" ]] || return 1
    done
  elif [[ "${cmd}" == strata && -z "${1:-}" ]]; then
    # Canonicalize before flock re-execs us: picker authority checks the leased argv.
    set -- "${IQ3_PRESET}" "${@:2}"
  fi
  case "${cmd}" in
    infer|strata|local|sglang|sglang-request|context|model)
      if [[ "${leased}" == 0 && -z "${STRATA_UNIT_BOOTSTRAP:-}" ]]; then
        mkdir -p "$(dirname "${STATE_FILE}")"
        # The flock supervisor alone owns the FD. No launched daemon or
        # bootstrap child inherits it; internal dispatch is positional only.
        if [[ ! -e "${SGLANG_CAMPAIGN_POINTER}" && ! -L "${SGLANG_CAMPAIGN_POINTER}" ]]; then
          PICKER_SELECTION_NS="$(python3 -c 'import time; print(time.monotonic_ns())')" || return 1
          export PICKER_SELECTION_NS
          exec flock --exclusive --nonblock --close "${INFER_DATA_DIR}/inference-skill-20261117/.next128-gpu-campaign.lock" \
            flock --exclusive --close "${STATE_FILE}.switch.lock" "$0" --switch-lease "${cmd}" "$@"
        fi
        exec flock --exclusive --close "${STATE_FILE}.switch.lock" "$0" --switch-lease "${cmd}" "$@"
      fi
      ;;
  esac
  if [[ "${cmd}" == sglang-request || ( "${PICKER_REQUEST:-}" == 1 && ( "${cmd}" == context || "${cmd}" == model ) ) ]]; then
    [[ "$(read_state_engine)" != local && "$(local_unit_state)" == inactive ]] || {
      echo "local engine may only be changed by an explicit picker selection" >&2
      return 1
    }
  fi
  case "${cmd}" in
    status) cmd_status ;;
    list) cmd_list ;;
    infer) cmd_infer ;;
    local) cmd_local "$@" ;;
    strata) cmd_strata "$1" ;;
    sglang) start_sglang ;;
    sglang-request) select_sglang_for_request ;;
    sglang-preflight) sglang_preflight ;;
    context|model)
      "${SCRIPT_DIR}/switch-${cmd}.sh" --validate "$@" || return 1
      register_sglang_transition infer || return 1
      stop_sglang || return 1
      stop_strata_unit || return 1
      stop_strata || return 1
      stop_infer || return 1
      wait_port_quiet || return 1
      "${SCRIPT_DIR}/switch-${cmd}.sh" --switch-lease "$@" || return 1
      write_state infer ""
      ;;
    -h|--help|help|"") usage ;;
    *) echo "unknown command: ${cmd}" >&2; usage >&2; return 1 ;;
  esac
}

finish_picker() {
  local status=$?
  trap - EXIT
  if (( status != 0 )); then printf '%s\n' "${PICKER_PHASE:-admission}" >"${PICKER_TX}/aborted" || status=1; fi
  if [[ -n "${PICKER_MONITOR:-}" ]]; then
    touch "${PICKER_TX}/finish" || status=1
    wait "${PICKER_MONITOR}" || status=1
  else
    status=1
  fi
  local selected_local=0 invocation=''
  if [[ -f "${PICKER_TX}/local-target" ]]; then
    selected_local=1
    if (( status == 0 )); then
      invocation="$(<"${PICKER_TX}/accepted-invocation")" &&
        [[ "${invocation}" =~ ^[0-9a-f]{32}$ && "$(local_unit_state)" == running &&
           "${invocation}" == "$(systemctl --user show "${LOCAL_UNIT}" -p InvocationID --value)" ]] &&
        write_state local "${PICKER_TARGET}" "${invocation}" || status=1
    fi
  fi
  rm -r -- "${PICKER_TX}" || status=1
  if [[ "${status}" == 0 && "${PICKER_TARGET}" == iq3 ]]; then
    emit_stage ready "engine=strata preset=${IQ3_PRESET}"
  elif [[ "${status}" == 0 && "${selected_local}" == 1 ]]; then
    emit_stage ready "engine=local preset=${PICKER_TARGET}"
  fi
  exit "${status}"
}

unset PICKER_TX PICKER_TARGET PICKER_MONITOR HANDOFF_ROOT
main "$@"
if [[ -n "${PICKER_TX:-}" ]]; then
  python3 -B "${QUALITY_RUNTIME}" picker-incoming --tx "${PICKER_TX}" --target "${PICKER_TARGET}"
fi
