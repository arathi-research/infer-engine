#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${ENV_FILE:-${ROOT_DIR}/infer-server.env}"
UNIT="${UNIT:-infer-qwen.service}"
MODELS_DIR="${MODELS_DIR:-$HOME/app/models}"
# shellcheck source=lib-bind-host.sh
source "${SCRIPT_DIR}/lib-bind-host.sh"
# shellcheck source=lib-model-profiles.sh
source "${SCRIPT_DIR}/lib-model-profiles.sh"

# Prefer first existing path (2070-friendly quants first).
pick_existing() {
  local p
  for p in "$@"; do
    if [[ -f "${p}" ]]; then
      echo "${p}"
      return 0
    fi
  done
  return 1
}

# Alias → preferred GGUF candidates (first hit wins).
resolve_alias_path() {
  local alias="$1"
  case "${alias}" in
    code|coder)
      pick_existing \
        "${MODELS_DIR}/Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf" \
        "${MODELS_DIR}/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf" \
        "${MODELS_DIR}/Qwen2.5-Coder-7B-Instruct-Q6_K.gguf"
      ;;
    office|qwen)
      pick_existing \
        "${MODELS_DIR}/Qwen2.5-7B-Instruct-Q4_K_M.gguf" \
        "${MODELS_DIR}/Qwen2.5-7B-Instruct-Q5_K_M.gguf" \
        "${MODELS_DIR}/Qwen2.5-7B-Instruct-Q6_K.gguf"
      ;;
    llama)
      pick_existing \
        "${MODELS_DIR}/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf" \
        "${MODELS_DIR}/Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf" \
        "${MODELS_DIR}/Meta-Llama-3.1-8B-Instruct-Q6_K.gguf"
      ;;
    vl|vision)
      pick_existing \
        "${MODELS_DIR}/Qwen_Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf" \
        "${MODELS_DIR}/Qwen_Qwen2.5-VL-7B-Instruct-Q5_K_M.gguf" \
        "${MODELS_DIR}/Qwen_Qwen2.5-VL-7B-Instruct-Q6_K.gguf"
      ;;
    glm)
      pick_existing \
        "${MODELS_DIR}/glm-4-9b-chat-Q4_K_M.gguf" \
        "${MODELS_DIR}/glm-4-9b-chat-Q5_K_M.gguf" \
        "${MODELS_DIR}/glm-4-9b-chat-Q6_K.gguf"
      ;;
    moe|qwen3moe)
      pick_existing \
        "${MODELS_DIR}/Qwen3-30B-A3B-Q4_K_M.gguf" \
        "${MODELS_DIR}/Qwen3-30B-A3B-Q5_K_M.gguf"
      ;;
    glmflash|glm47)
      pick_existing \
        "${MODELS_DIR}/GLM-4.7-Flash-Q4_K_M.gguf" \
        "${MODELS_DIR}/glm-4.7-flash-Q4_K_M.gguf" \
        "${MODELS_DIR}/glm-4.7-flash-Q4_K_M.gguf"
      ;;
    bonsai|bonsai8|bonsai-8)
      pick_existing \
        "${MODELS_DIR}/Bonsai-8B-Q1_0.gguf"
      ;;
    bonsai4|bonsai-4)
      pick_existing \
        "${MODELS_DIR}/Bonsai-4B-Q1_0.gguf"
      ;;
    bonsai17|bonsai-17|bonsai-1.7)
      pick_existing \
        "${MODELS_DIR}/Bonsai-1.7B-Q1_0.gguf"
      ;;
    tbonsai|tbonsai8|tbonsai-8)
      pick_existing \
        "${MODELS_DIR}/Ternary-Bonsai-8B-Q2_0_g64.gguf"
      ;;
    tbonsai4|tbonsai-4)
      pick_existing \
        "${MODELS_DIR}/Ternary-Bonsai-4B-Q2_0_g64.gguf"
      ;;
    tbonsai17|tbonsai-17|tbonsai-1.7)
      pick_existing \
        "${MODELS_DIR}/Ternary-Bonsai-1.7B-Q2_0_g64.gguf"
      ;;
    bonsai27|bonsai-27|bonsai-vl)
      pick_existing \
        "${MODELS_DIR}/Bonsai-27B-Q1_0.gguf"
      ;;
    *)
      return 1
      ;;
  esac
}

# Optional --mmproj (Bonsai-27B VL only). Empty stdout = none.
resolve_alias_mmproj() {
  local alias="$1"
  case "${alias}" in
    bonsai27|bonsai-27|bonsai-vl)
      pick_existing \
        "${MODELS_DIR}/Bonsai-27B-mmproj-Q8_0.gguf"
      ;;
    *)
      echo ""
      return 0
      ;;
  esac
}

is_known_alias() {
  case "$1" in
    code|coder|office|qwen|llama|vl|vision|glm|moe|qwen3moe|glmflash|glm47|\
    bonsai|bonsai8|bonsai-8|bonsai4|bonsai-4|bonsai17|bonsai-17|bonsai-1.7|\
    tbonsai|tbonsai8|tbonsai-8|tbonsai4|tbonsai-4|tbonsai17|tbonsai-17|tbonsai-1.7|\
    bonsai27|bonsai-27|bonsai-vl)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

usage() {
  cat <<EOF
Usage: $(basename "$0") <alias>|list|status

  moe|qwen3moe   Qwen3-30B-A3B (prefer Q4_K_M; 3090 daily)
  glmflash|glm47 GLM-4.7-Flash (prefer Q4_K_M)
  code|coder     Qwen2.5-Coder-7B (prefer Q5_K_M on disk, else Q4/Q6)
  office|qwen    Qwen2.5-7B-Instruct (prefer Q4_K_M)
  llama          Meta-Llama-3.1-8B-Instruct (prefer Q4_K_M)
  vl|vision      Qwen2.5-VL-7B (prefer Q4_K_M; text-only without mmproj)
  glm            glm-4-9b-chat (prefer Q4_K_M; tight on 8GB)
  bonsai-8       Bonsai-8B Q1_0 (fast tiny; also bonsai / bonsai8)
  tbonsai-8      Ternary-Bonsai-8B Q2_0_g64 (better tiny; also tbonsai)
  bonsai-27      Bonsai-27B Q1_0 + mmproj-Q8_0 (VL; also bonsai-vl)
  bonsai-4       Bonsai-4B Q1_0
  bonsai-1.7     Bonsai-1.7B Q1_0
  tbonsai-4      Ternary-Bonsai-4B Q2_0_g64
  tbonsai-1.7    Ternary-Bonsai-1.7B Q2_0_g64
  list           Show aliases + which GGUFs are present
  status         Print current MODEL_PATH / family / profile + unit state

Only one model is loaded at a time. Switching rewrites MODEL_PATH (and
MMPROJ_PATH for bonsai-27) in infer-server.env, re-applies the current
context profile with family-correct overrides (clears Qwen YaRN/spec when
leaving Coder; clears mmproj when leaving bonsai-27), and restarts ${UNIT}.
3090 picker (:8090 / :8080 overlay) shows moe + glmflash plus named
presets and Strata handoff. Legacy 2070 aliases still work from CLI when
their GGUFs are restored.
EOF
}

env_get() {
  local key="$1"
  if [[ ! -f "${ENV_FILE}" ]]; then
    echo "(missing ${ENV_FILE})"
    return
  fi
  grep -E "^[[:space:]]*${key}=" "${ENV_FILE}" | head -n1 | cut -d= -f2- || echo "(unset)"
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

current_model_path() {
  env_get MODEL_PATH
}

cmd_status() {
  local path family
  path="$(current_model_path)"
  family="$(detect_model_family "${path}")"
  echo "MODEL_PATH=${path}"
  echo "MODEL_FAMILY=${family}"
  echo "MODEL_ALIAS=$(env_get MODEL_ALIAS)"
  echo "MMPROJ_PATH=$(env_get MMPROJ_PATH)"
  echo "CONTEXT_PROFILE=$(env_get CONTEXT_PROFILE)"
  echo "CTX=$(env_get CTX) OVERRIDE_KV=$(env_get OVERRIDE_KV)"
  echo "SPEC_TYPE=$(env_get SPEC_TYPE)"
  systemctl --user status "${UNIT}" --no-pager || true
}

cmd_list() {
  local alias path mmproj extra
  printf '%-12s %-8s %s\n' "ALIAS" "ON_DISK" "PREFERRED_PATH"
  for alias in moe glmflash \
    code office llama vl glm \
    bonsai-8 tbonsai-8 bonsai-27 \
    bonsai-4 bonsai-1.7 tbonsai-4 tbonsai-1.7; do
    extra=""
    if path="$(resolve_alias_path "${alias}")"; then
      if [[ "${alias}" == "bonsai-27" ]]; then
        if mmproj="$(resolve_alias_mmproj "${alias}")"; then
          extra=" + $(basename "${mmproj}")"
        else
          extra=" + mmproj MISSING"
        fi
      fi
      printf '%-12s %-8s %s%s\n' "${alias}" "yes" "${path}" "${extra}"
    else
      printf '%-12s %-8s %s\n' "${alias}" "NO" "(restore into ${MODELS_DIR})"
    fi
  done
  echo
  echo "Current: MODEL_PATH=$(current_model_path) MMPROJ_PATH=$(env_get MMPROJ_PATH)"
}

wait_ready() {
  local host port base_url host_raw
  host="127.0.0.1"
  port="8080"
  if [[ -f "${ENV_FILE}" ]]; then
    # shellcheck disable=SC1090
    set -a
    source "${ENV_FILE}"
    set +a
    host_raw="${HOST:-tailscale}"
    port="${PORT:-8080}"
    case "${LOOPBACK_FORWARD:-auto}" in
      0|off|false|no|OFF|FALSE|NO)
        host="$(resolve_bind_host "${host_raw}")"
        ;;
      *)
        if [[ "${host_raw}" == "127.0.0.1" || "${host_raw}" == "::1" ]]; then
          host="${host_raw}"
        else
          host="127.0.0.1"
        fi
        ;;
    esac
  fi
  base_url="http://${host}:${port}"

  local i
  for i in $(seq 1 90); do
    if curl -sS -o /dev/null -w '%{http_code}' --max-time 2 "${base_url}/v1/models" 2>/dev/null | grep -q '^200$'; then
      echo "Ready: ${base_url}/v1/models (HTTP 200) after ~${i}s"
      return 0
    fi
    sleep 1
  done
  echo "Timed out waiting for ${base_url}/v1/models after 90s" >&2
  systemctl --user status "${UNIT}" --no-pager >&2 || true
  return 1
}

set_model_path() {
  local new_path="$1"
  if [[ ! -f "${ENV_FILE}" ]]; then
    echo "Missing env file: ${ENV_FILE}" >&2
    echo "Copy infer-server.env.example to infer-server.env first." >&2
    exit 1
  fi
  if [[ ! -f "${new_path}" ]]; then
    echo "Model file not found: ${new_path}" >&2
    echo "Restore/download the GGUF into ${MODELS_DIR} before switching." >&2
    exit 1
  fi
  if ! grep -qE '^[[:space:]]*MODEL_PATH=' "${ENV_FILE}"; then
    echo "No MODEL_PATH= line in ${ENV_FILE}" >&2
    exit 1
  fi
  [[ "${VALIDATE_ONLY}" == 0 ]] || return 0
  set_or_add_env MODEL_PATH "${new_path}"
}

apply_resolved_profile_to_env() {
  set_or_add_env CTX "${RES_CTX}"
  set_or_add_env CTK "${RES_CTK}"
  set_or_add_env CTV "${RES_CTV}"
  set_or_add_env KV_OFFLOAD "${RES_KV_OFFLOAD}"
  set_or_add_env CONTEXT_PROFILE "${RES_PROFILE}"
  set_or_add_env MODEL_FAMILY "${1}"
  set_or_add_env ROPE_SCALING "${RES_ROPE_SCALING}"
  set_or_add_env ROPE_SCALE "${RES_ROPE_SCALE}"
  set_or_add_env YARN_ORIG_CTX "${RES_YARN_ORIG_CTX}"
  set_or_add_env OVERRIDE_KV "${RES_OVERRIDE_KV}"
  set_or_add_env SPEC_TYPE "${RES_SPEC_TYPE}"
  set_or_add_env SPEC_DRAFT_MODEL "${RES_SPEC_DRAFT_MODEL}"
  set_or_add_env SPEC_DRAFT_N_MAX "${RES_SPEC_DRAFT_N_MAX}"
  set_or_add_env SPEC_DRAFT_NGL "${RES_SPEC_DRAFT_NGL}"
  set_or_add_env SPEC_NGRAM_SIZE_N ""
  set_or_add_env SPEC_NGRAM_SIZE_M ""
  set_or_add_env SPEC_NGRAM_MIN_HITS ""
}

switch_to() {
  local alias="$1"
  local path family want_profile mmproj
  if ! path="$(resolve_alias_path "${alias}")"; then
    echo "No GGUF on disk for alias '${alias}'." >&2
    echo "Restore into ${MODELS_DIR}, then re-run. Try: $(basename "$0") list" >&2
    exit 1
  fi

  mmproj=""
  case "${alias}" in
    bonsai27|bonsai-27|bonsai-vl)
      if ! mmproj="$(resolve_alias_mmproj "${alias}")"; then
        echo "bonsai-27 requires mmproj at ${MODELS_DIR}/Bonsai-27B-mmproj-Q8_0.gguf" >&2
        exit 1
      fi
      ;;
  esac

  family="$(detect_model_family "${path}")"
  want_profile="$(env_get CONTEXT_PROFILE)"
  if [[ -z "${want_profile}" || "${want_profile}" == "(unset)" || "${want_profile}" == "(missing ${ENV_FILE})" ]]; then
    want_profile="daily"
  fi
  # Leaving Coder with daily-spec active → drop to daily (no wrong draft pair).
  if [[ "${want_profile}" == "daily-spec" ]] && ! supports_daily_spec "${path}"; then
    echo "Note: clearing daily-spec (Coder-only) → daily for ${alias}" >&2
    want_profile="daily"
  fi

  echo "Switching to ${alias}: ${path}"
  if [[ -n "${mmproj}" ]]; then
    echo "  mmproj=${mmproj}"
  fi
  echo "  family=${family} re-applying context profile=${want_profile}"
  set_model_path "${path}"
  resolve_profile "${family}" "${want_profile}" "${path}"
  profile_summary_line
  if [[ "${RES_PROFILE}" == "daily-spec" && ! -f "${RES_SPEC_DRAFT_MODEL}" ]]; then
    echo "daily-spec requires draft GGUF at ${RES_SPEC_DRAFT_MODEL}" >&2
    exit 1
  fi
  [[ "${VALIDATE_ONLY}" == 0 ]] || return 0
  apply_resolved_profile_to_env "${family}"
  set_or_add_env MMPROJ_PATH "${mmproj}"
  set_or_add_env MODEL_ALIAS "$(resolve_switch_alias_name "${alias}" "${path}")"
  echo "Updated ${ENV_FILE}"
  systemctl --user restart "${UNIT}"
  echo "Restarted ${UNIT}; waiting for readiness…"
  wait_ready
  echo "MODEL_PATH=$(current_model_path)"
  echo "MMPROJ_PATH=$(env_get MMPROJ_PATH)"
  echo "MODEL_ALIAS=$(env_get MODEL_ALIAS)"
  echo "MODEL_FAMILY=$(env_get MODEL_FAMILY) CONTEXT_PROFILE=$(env_get CONTEXT_PROFILE) CTX=$(env_get CTX)"
}

main() {
  VALIDATE_ONLY=0
  if [[ "${1:-}" == "--validate" ]]; then
    VALIDATE_ONLY=1
    shift
  elif [[ "${1:-}" == "--switch-lease" ]]; then
    shift
  elif [[ $# -eq 1 ]] && is_known_alias "$1"; then
    exec "${SCRIPT_DIR}/switch-engine.sh" model "$@"
  fi
  if [[ $# -ne 1 ]]; then
    usage >&2
    exit 1
  fi
  case "$1" in
    list) cmd_list ;;
    status) cmd_status ;;
    -h|--help|help) usage ;;
    *)
      if is_known_alias "$1"; then
        switch_to "$1"
      else
        usage >&2
        exit 1
      fi
      ;;
  esac
}

main "$@"
