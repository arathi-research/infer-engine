#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_FILE="${ENV_FILE:-${ROOT_DIR}/infer-server.env}"
# shellcheck source=lib-bind-host.sh
source "${SCRIPT_DIR}/lib-bind-host.sh"
# shellcheck source=lib-model-profiles.sh
source "${SCRIPT_DIR}/lib-model-profiles.sh"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Missing env file: ${ENV_FILE}" >&2
  echo "Copy infer-server.env.example to infer-server.env and edit paths." >&2
  exit 1
fi

set -a
# shellcheck disable=SC1090
source "${ENV_FILE}"
set +a

: "${MODEL_PATH:?MODEL_PATH is required}"
: "${LLAMA_SERVER_BIN:?LLAMA_SERVER_BIN is required}"

HOST_RAW="${HOST:-tailscale}"
PORT="${PORT:-8080}"
HOST="$(resolve_bind_host "${HOST_RAW}")"
# When llama binds Tailscale (or any non-loopback) IP only, keep 127.0.0.1:PORT
# working via a tiny forwarder so local scripts / context-router stay unbroken.
LOOPBACK_FORWARD="${LOOPBACK_FORWARD:-auto}"
NGL="${NGL:-999}"
CTX="${CTX:-32768}"
CTK="${CTK:-q8_0}"
CTV="${CTV:-q8_0}"
# 1 / on / true → --kv-offload (KV on GPU, llama.cpp default)
# 0 / off / false → --no-kv-offload (KV on host RAM)
KV_OFFLOAD="${KV_OFFLOAD:-1}"
NP="${NP:-1}"
THREADS="${THREADS:-4}"
FA="${FA:-on}"
BATCH="${BATCH:-512}"
UBATCH="${UBATCH:-256}"
# :8080 --alias is the real GGUF / family name. gpt-4o-mini* is :8090 Cursor-only.
if [[ -z "${MODEL_ALIAS:-}" || "${MODEL_ALIAS}" == gpt-4o-mini || "${MODEL_ALIAS}" == gpt-4o-mini-* ]]; then
  MODEL_ALIAS="$(gguf_display_alias "${MODEL_PATH}")"
fi
# Patched llama Web UI (model-pill → context-profile dropdown). Empty disables --path.
# Default: infer-server/.ui-llama produced by scripts/patch-llama-ui.sh
STATIC_PATH="${STATIC_PATH:-${ROOT_DIR}/.ui-llama}"

# Optional long-context RoPE/YaRN (required for CTX > model training ctx on Qwen2.5).
# Leave empty for daily/native 32k.
ROPE_SCALING="${ROPE_SCALING:-}"
ROPE_SCALE="${ROPE_SCALE:-}"
YARN_ORIG_CTX="${YARN_ORIG_CTX:-}"
# e.g. qwen2.context_length=int:131072 — needed so llama-server does not cap n_ctx_slot
OVERRIDE_KV="${OVERRIDE_KV:-}"
# Optional multimodal projector (Bonsai-27B VL). Empty = text-only.
MMPROJ_PATH="${MMPROJ_PATH:-}"

# Speculative decoding (opt-in; leave SPEC_TYPE empty / none for default daily).
# Examples: ngram-simple | draft-simple
SPEC_TYPE="${SPEC_TYPE:-}"
SPEC_DRAFT_MODEL="${SPEC_DRAFT_MODEL:-}"
SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-}"
SPEC_DRAFT_NGL="${SPEC_DRAFT_NGL:-}"
SPEC_NGRAM_SIZE_N="${SPEC_NGRAM_SIZE_N:-}"
SPEC_NGRAM_SIZE_M="${SPEC_NGRAM_SIZE_M:-}"
SPEC_NGRAM_MIN_HITS="${SPEC_NGRAM_MIN_HITS:-}"

if [[ ! -x "${LLAMA_SERVER_BIN}" ]]; then
  echo "llama-server not found or not executable: ${LLAMA_SERVER_BIN}" >&2
  exit 1
fi

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "Model file not found: ${MODEL_PATH}" >&2
  exit 1
fi

case "${KV_OFFLOAD}" in
  1|on|true|yes|ON|TRUE|YES)
    KV_OFFLOAD_FLAG=(--kv-offload)
    ;;
  0|off|false|no|OFF|FALSE|NO)
    KV_OFFLOAD_FLAG=(--no-kv-offload)
    ;;
  *)
    echo "Invalid KV_OFFLOAD=${KV_OFFLOAD} (use 1/0)" >&2
    exit 1
    ;;
esac

EXTRA_ARGS=()
if [[ -n "${ROPE_SCALING}" ]]; then
  EXTRA_ARGS+=(--rope-scaling "${ROPE_SCALING}")
fi
if [[ -n "${ROPE_SCALE}" ]]; then
  EXTRA_ARGS+=(--rope-scale "${ROPE_SCALE}")
fi
if [[ -n "${YARN_ORIG_CTX}" ]]; then
  EXTRA_ARGS+=(--yarn-orig-ctx "${YARN_ORIG_CTX}")
fi
if [[ -n "${OVERRIDE_KV}" ]]; then
  EXTRA_ARGS+=(--override-kv "${OVERRIDE_KV}")
fi
if [[ -n "${MMPROJ_PATH}" ]]; then
  if [[ ! -f "${MMPROJ_PATH}" ]]; then
    echo "mmproj not found: ${MMPROJ_PATH}" >&2
    exit 1
  fi
  EXTRA_ARGS+=(--mmproj "${MMPROJ_PATH}")
fi

# Speculative decode: only emit flags when explicitly configured.
if [[ -n "${SPEC_TYPE}" && "${SPEC_TYPE}" != "none" ]]; then
  EXTRA_ARGS+=(--spec-type "${SPEC_TYPE}")
  if [[ -n "${SPEC_DRAFT_N_MAX}" ]]; then
    EXTRA_ARGS+=(--spec-draft-n-max "${SPEC_DRAFT_N_MAX}")
  fi
  if [[ -n "${SPEC_NGRAM_SIZE_N}" ]]; then
    EXTRA_ARGS+=(--spec-ngram-simple-size-n "${SPEC_NGRAM_SIZE_N}")
  fi
  if [[ -n "${SPEC_NGRAM_SIZE_M}" ]]; then
    EXTRA_ARGS+=(--spec-ngram-simple-size-m "${SPEC_NGRAM_SIZE_M}")
  fi
  if [[ -n "${SPEC_NGRAM_MIN_HITS}" ]]; then
    EXTRA_ARGS+=(--spec-ngram-simple-min-hits "${SPEC_NGRAM_MIN_HITS}")
  fi
  case "${SPEC_TYPE}" in
    *draft*)
      if [[ -z "${SPEC_DRAFT_MODEL}" ]]; then
        echo "SPEC_TYPE=${SPEC_TYPE} requires SPEC_DRAFT_MODEL" >&2
        exit 1
      fi
      if [[ ! -f "${SPEC_DRAFT_MODEL}" ]]; then
        echo "Draft model not found: ${SPEC_DRAFT_MODEL}" >&2
        exit 1
      fi
      EXTRA_ARGS+=(--spec-draft-model "${SPEC_DRAFT_MODEL}")
      if [[ -n "${SPEC_DRAFT_NGL}" ]]; then
        EXTRA_ARGS+=(--spec-draft-ngl "${SPEC_DRAFT_NGL}")
      fi
      ;;
  esac
fi

# Loopback forward only when llama binds a single non-loopback address
# (e.g. Tailscale IP). Skip for 0.0.0.0/:: — those already include loopback,
# and a second 127.0.0.1 bind would EADDRINUSE.
if [[ "${HOST}" != "127.0.0.1" && "${HOST}" != "::1" && "${HOST}" != "0.0.0.0" && "${HOST}" != "::" ]]; then
  case "${LOOPBACK_FORWARD}" in
    0|off|false|no|OFF|FALSE|NO) ;;
    1|on|true|yes|ON|TRUE|YES|auto|AUTO)
      python3 "${SCRIPT_DIR}/loopback-forward.py" \
        --listen-host 127.0.0.1 \
        --listen-port "${PORT}" \
        --to-host "${HOST}" \
        --to-port "${PORT}" &
      ;;
    *)
      echo "Invalid LOOPBACK_FORWARD=${LOOPBACK_FORWARD} (use auto/1/0)" >&2
      exit 1
      ;;
  esac
fi

PATH_ARGS=()
if [[ -n "${STATIC_PATH}" ]]; then
  if [[ ! -f "${STATIC_PATH}/index.html" ]]; then
    echo "STATIC_PATH=${STATIC_PATH} missing index.html — run ./scripts/patch-llama-ui.sh" >&2
    exit 1
  fi
  # Re-inject on every start (code / bonsai-27 / any GGUF) so the dark card
  # with Qwen Coder is never missing after switch-model.sh restarts this unit.
  if ! UI_STATIC_PATH="${STATIC_PATH}" "${SCRIPT_DIR}/patch-llama-ui.sh" --inject-only; then
    echo "failed to inject llama UI overlay into ${STATIC_PATH}" >&2
    exit 1
  fi
  if ! grep -q "infer-context-profile" "${STATIC_PATH}/index.html"; then
    echo "STATIC_PATH UI is unpatched after inject — run ./scripts/patch-llama-ui.sh" >&2
    exit 1
  fi
  PATH_ARGS+=(--path "${STATIC_PATH}")
  echo "llama-server UI path=${STATIC_PATH} (model+context overlay, re-injected)" >&2
fi

echo "llama-server bind host=${HOST} port=${PORT} alias=${MODEL_ALIAS} (HOST token=${HOST_RAW})" >&2

exec "${LLAMA_SERVER_BIN}" \
  -m "${MODEL_PATH}" \
  -a "${MODEL_ALIAS}" \
  -ngl "${NGL}" \
  -c "${CTX}" \
  -ctk "${CTK}" \
  -ctv "${CTV}" \
  "${KV_OFFLOAD_FLAG[@]}" \
  "${EXTRA_ARGS[@]}" \
  "${PATH_ARGS[@]}" \
  -np "${NP}" \
  -t "${THREADS}" \
  -b "${BATCH}" \
  -ub "${UBATCH}" \
  -fa "${FA}" \
  --jinja \
  --host "${HOST}" \
  --port "${PORT}"
