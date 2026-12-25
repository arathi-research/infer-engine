#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# Direct context changes enter the same exclusive engine handoff transaction.
# The internal positional token is consumed here, never exported to children.
VALIDATE_ONLY=0
if [[ "${1:-}" == "--validate" ]]; then
  VALIDATE_ONLY=1
  shift
elif [[ "${1:-}" == "--switch-lease" ]]; then
  shift
elif [[ "${1:-}" == daily || "${1:-}" == daily-spec || "${1:-}" == long-gpu || "${1:-}" == long-ram ]]; then
  exec "${SCRIPT_DIR}/switch-engine.sh" context "$@"
fi
ENV_FILE="${ENV_FILE:-${ROOT_DIR}/infer-server.env}"
UNIT="${UNIT:-infer-qwen.service}"
# shellcheck source=lib-bind-host.sh
source "${SCRIPT_DIR}/lib-bind-host.sh"
# shellcheck source=lib-model-profiles.sh
source "${SCRIPT_DIR}/lib-model-profiles.sh"

usage() {
  cat <<EOF
Usage: $(basename "$0") daily|daily-spec|long-gpu|long-ram|status|options

  daily       Short/fast window (family-specific CTX; see below)
  daily-spec  Same as daily + Qwen2.5-Coder-0.5B draft (Coder target only)
  long-gpu    Longer context, KV on GPU
  long-ram    Longest practical context, KV on host RAM
  status      Print CONTEXT_PROFILE / CTX / KV / RoPE / SPEC + unit state
  options     JSON context rows for the loaded family (UI / router)

Family-aware knobs (from MODEL_PATH via lib-model-profiles.sh; GGUF metadata):
  qwen2    daily=32768 native; long-gpu=65536 YaRN×2 + qwen2.context_length;
           long-ram=131072 YaRN×4 + RAM KV. daily-spec = Coder-7B + 0.5B draft only
           (office / Qwen2.5-7B-* is the same family + CTX, no spec)
  qwen2vl  daily=32768 speed clip; long-gpu=65536; long-ram=128000 — train 128000,
           no YaRN / no qwen2.* override (text-only without mmproj)
  llama    daily=32768 speed; long-gpu=65536; long-ram=131072 — train 131072, no YaRN
  glm      daily=16384; long-gpu=32768 tight; long-ram=65536 RAM — Q4-only on 8GB, no YaRN
  bonsai   daily=32768; long=32768 (1.7/4B, options available=false) or 65536 (8B) —
           Qwen3 native train; no CLI YaRN (GGUF may already bake yarn to train ctx)
  bonsaivl daily=16384 + mmproj; long-gpu=32768 tight (hybrid attn, no GPU smoke);
           long-ram=65536 RAM cap (train 262144, not 262k on 8GB); no YaRN

Rewrites CTX/CTK/CTV/KV_OFFLOAD/CONTEXT_PROFILE/RoPE/OVERRIDE_KV/SPEC_* in
infer-server.env and restarts ${UNIT}. Does not change MODEL_PATH.
See docs/context-ladder.md (Qwen measured) and LOCAL-LLM-ON-2070.md.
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

cmd_status() {
  local path family
  path="$(env_get MODEL_PATH)"
  family="$(detect_model_family "${path}")"
  echo "MODEL_PATH=${path}"
  echo "MODEL_FAMILY=${family}"
  echo "MODEL_ALIAS=$(env_get MODEL_ALIAS)"
  echo "MMPROJ_PATH=$(env_get MMPROJ_PATH)"
  echo "CONTEXT_PROFILE=$(env_get CONTEXT_PROFILE)"
  echo "CTX=$(env_get CTX)"
  echo "CTK=$(env_get CTK)"
  echo "CTV=$(env_get CTV)"
  echo "KV_OFFLOAD=$(env_get KV_OFFLOAD)"
  echo "ROPE_SCALING=$(env_get ROPE_SCALING)"
  echo "ROPE_SCALE=$(env_get ROPE_SCALE)"
  echo "YARN_ORIG_CTX=$(env_get YARN_ORIG_CTX)"
  echo "OVERRIDE_KV=$(env_get OVERRIDE_KV)"
  echo "SPEC_TYPE=$(env_get SPEC_TYPE)"
  echo "SPEC_DRAFT_MODEL=$(env_get SPEC_DRAFT_MODEL)"
  echo "SPEC_DRAFT_N_MAX=$(env_get SPEC_DRAFT_N_MAX)"
  echo "SPEC_DRAFT_NGL=$(env_get SPEC_DRAFT_NGL)"
  systemctl --user status "${UNIT}" --no-pager || true
}

cmd_options() {
  local path family p tmp
  path="$(env_get MODEL_PATH)"
  family="$(detect_model_family "${path}")"
  tmp="$(mktemp)"
  {
    printf 'meta\t%s\t%s\n' "${family}" "${path}"
    for p in daily daily-spec long-gpu long-ram; do
      resolve_profile "${family}" "${p}" "${path}" 2>/dev/null
      printf 'row\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "${p}" \
        "${RES_PROFILE}" \
        "${RES_CTX}" \
        "${RES_KV_OFFLOAD}" \
        "${RES_SPEC_TYPE:-}" \
        "${RES_SPEC_DRAFT_MODEL:-}"
    done
  } >"${tmp}"
  python3 - "${tmp}" <<'PY'
import json, os, sys

label = {
    "daily": "Daily",
    "daily-spec": "Daily Spec",
    "long-gpu": "Long GPU",
    "long-ram": "Long RAM",
}

def fmt_k(n):
    try:
        n = int(n)
    except (TypeError, ValueError):
        return "?"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}k"
    return str(n)

family = "unknown"
path = ""
rows = []
with open(sys.argv[1], encoding="utf-8") as fh:
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if not parts:
            continue
        if parts[0] == "meta" and len(parts) >= 3:
            family, path = parts[1], parts[2]
        elif parts[0] == "row" and len(parts) >= 6:
            rows.append(
                {
                    "id": parts[1],
                    "applied": parts[2],
                    "n_ctx": int(parts[3]) if str(parts[3]).isdigit() else parts[3],
                    "kv_offload": parts[4],
                    "spec": parts[5],
                    "draft": parts[6] if len(parts) > 6 else "",
                }
            )

daily_ctx = None
for r in rows:
    if r["id"] == "daily":
        daily_ctx = r["n_ctx"] if isinstance(r["n_ctx"], int) else None

out = []
for r in rows:
    pid = r["id"]
    ctx = r["n_ctx"]
    available = True
    reason = ""
    if pid == "daily-spec":
        draft = r.get("draft") or ""
        if r.get("applied") != "daily-spec" or not r.get("spec"):
            available = False
            reason = "no draft for this family"
        elif not draft or not os.path.isfile(draft):
            available = False
            reason = "draft GGUF missing"
    if pid in ("long-gpu", "long-ram") and isinstance(ctx, int) and isinstance(daily_ctx, int):
        if ctx <= daily_ctx:
            available = False
            reason = "no extra context vs daily"
    k = fmt_k(ctx)
    if pid == "daily":
        hint = f"{k} · fast"
    elif pid == "daily-spec":
        hint = f"{k} · draft 0.5B"
    elif pid == "long-ram":
        hint = f"{k} · RAM KV"
    else:
        hint = k
    out.append(
        {
            "id": pid,
            "label": label.get(pid, pid),
            "hint": hint,
            "n_ctx": ctx,
            "available": available,
            "reason": reason,
        }
    )

print(
    json.dumps(
        {"family": family, "model_path": path, "profiles": out},
        separators=(",", ":"),
    )
)
PY
  rm -f "${tmp}"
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
  for i in $(seq 1 180); do
    if curl -sS -o /dev/null -w '%{http_code}' --max-time 2 "${base_url}/v1/models" 2>/dev/null | grep -q '^200$'; then
      echo "Ready: ${base_url}/v1/models (HTTP 200) after ~${i}s"
      return 0
    fi
    sleep 1
  done
  echo "Timed out waiting for ${base_url}/v1/models after 180s" >&2
  systemctl --user status "${UNIT}" --no-pager >&2 || true
  return 1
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

apply_profile() {
  local profile="$1"
  local model_path family

  if [[ ! -f "${ENV_FILE}" ]]; then
    echo "Missing env file: ${ENV_FILE}" >&2
    echo "Copy infer-server.env.example to infer-server.env first." >&2
    exit 1
  fi

  model_path="$(env_get MODEL_PATH)"
  if [[ -z "${model_path}" || "${model_path}" == "(unset)" || "${model_path}" == "(missing ${ENV_FILE})" ]]; then
    echo "MODEL_PATH unset in ${ENV_FILE}" >&2
    exit 1
  fi
  family="$(detect_model_family "${model_path}")"

  if [[ "${profile}" == "daily-spec" ]] && ! supports_daily_spec "${model_path}"; then
    echo "daily-spec requires a Qwen2.5-Coder-7B target (got $(basename "${model_path}"))." >&2
    echo "Switch with ./scripts/switch-model.sh code first, or use daily/long-gpu/long-ram." >&2
    exit 1
  fi

  resolve_profile "${family}" "${profile}" "${model_path}"

  if [[ "${RES_PROFILE}" == "daily-spec" ]]; then
    if [[ ! -f "${RES_SPEC_DRAFT_MODEL}" ]]; then
      echo "daily-spec requires draft GGUF at ${RES_SPEC_DRAFT_MODEL}" >&2
      echo "Download bartowski/Qwen2.5-Coder-0.5B-Instruct-GGUF Q4_K_M first." >&2
      exit 1
    fi
  fi
  [[ "${VALIDATE_ONLY}" == 0 ]] || return 0

  set_or_add_env CTX "${RES_CTX}"
  set_or_add_env CTK "${RES_CTK}"
  set_or_add_env CTV "${RES_CTV}"
  set_or_add_env KV_OFFLOAD "${RES_KV_OFFLOAD}"
  set_or_add_env CONTEXT_PROFILE "${RES_PROFILE}"
  set_or_add_env MODEL_FAMILY "${family}"
  set_or_add_env ROPE_SCALING "${RES_ROPE_SCALING}"
  set_or_add_env ROPE_SCALE "${RES_ROPE_SCALE}"
  set_or_add_env YARN_ORIG_CTX "${RES_YARN_ORIG_CTX}"
  set_or_add_env OVERRIDE_KV "${RES_OVERRIDE_KV}"
  set_or_add_env SPEC_TYPE "${RES_SPEC_TYPE}"
  set_or_add_env SPEC_DRAFT_MODEL "${RES_SPEC_DRAFT_MODEL}"
  set_or_add_env SPEC_DRAFT_N_MAX "${RES_SPEC_DRAFT_N_MAX}"
  set_or_add_env SPEC_DRAFT_NGL "${RES_SPEC_DRAFT_NGL}"
  # Clear ngram knobs on every switch (ngram was P0 NO-GO; avoid stale env).
  set_or_add_env SPEC_NGRAM_SIZE_N ""
  set_or_add_env SPEC_NGRAM_SIZE_M ""
  set_or_add_env SPEC_NGRAM_MIN_HITS ""
  # :8080 --alias is the real GGUF name. Rewrite leftover Cursor catalog ids.
  current_alias="$(env_get MODEL_ALIAS)"
  if [[ -z "${current_alias}" || "${current_alias}" == "(unset)" || "${current_alias}" == gpt-4o-mini || "${current_alias}" == gpt-4o-mini-* ]]; then
    set_or_add_env MODEL_ALIAS "$(gguf_display_alias "${model_path}")"
  fi
}

switch_to() {
  local profile="$1"
  local model_path family

  case "${profile}" in
    daily|daily-spec|long-gpu|long-ram) ;;
    *)
      usage >&2
      exit 1
      ;;
  esac

  model_path="$(env_get MODEL_PATH)"
  family="$(detect_model_family "${model_path}")"

  echo "Switching context profile → ${profile} (family=${family}, model=$(basename "${model_path}"))"
  # Dry-resolve for user-facing summary before writing.
  resolve_profile "${family}" "${profile}" "${model_path}"
  profile_summary_line

  apply_profile "${profile}"
  [[ "${VALIDATE_ONLY}" == 0 ]] || return 0
  echo "Updated ${ENV_FILE}"
  systemctl --user restart "${UNIT}"
  echo "Restarted ${UNIT}; waiting for readiness…"
  wait_ready
  local n_ctx
  n_ctx="$(curl -sS --max-time 5 "http://127.0.0.1:8080/props" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["default_generation_settings"]["n_ctx"])' 2>/dev/null || echo "?")"
  echo "Server n_ctx (slot)=${n_ctx}"
  cmd_status
}

main() {
  if [[ $# -ne 1 ]]; then
    usage >&2
    exit 1
  fi
  case "$1" in
    daily|daily-spec|long-gpu|long-ram) switch_to "$1" ;;
    status) cmd_status ;;
    options) cmd_options ;;
    -h|--help|help) usage ;;
    *)
      usage >&2
      exit 1
      ;;
  esac
}

main "$@"
