#!/usr/bin/env bash
# Shared model-family detection + context-profile resolution for infer-server.
# Sourced by switch-model.sh and switch-context.sh (not executed alone).
#
# Families (GGUF metadata measured on disk; do not invent CLI YaRN except qwen2):
#   qwen2    — Qwen2.5 Coder / Instruct; qwen2.context_length=32768; CLI YaRN + override past 32k
#              office (Qwen2.5-7B-*) shares this family / CTX; daily-spec is Coder-7B only
#   qwen2vl  — Qwen2.5-VL; qwen2vl.context_length=128000; no YaRN / no qwen2.* override;
#              text-only without mmproj
#   llama    — Llama 3.1; llama.context_length=131072; no YaRN ≤128k
#   glm      — glm-4-9b-chat; chatglm.context_length=131072; no YaRN; Q4-only on 8GB
#   bonsai   — prism-ml 1.7/4B train 32768, 8B train 65536 (qwen3.*); GGUF may bake yarn
#              to reach train ctx — do not add CLI YaRN / qwen2.* override
#   bonsaivl — Bonsai-27B Q1_0 + mmproj (qwen35.context_length=262144, full attn every 4th
#              layer); 8GB-capped CTX; no CLI YaRN

# shellcheck disable=SC2034

DEFAULT_DRAFT_MODEL="${DEFAULT_DRAFT_MODEL:-$HOME/app/models/Qwen2.5-Coder-0.5B-Instruct-Q4_K_M.gguf}"

# llama-server --alias for :8080 UI / /v1/models. Cursor catalog ids (gpt-4o-mini*)
# stay on the :8090 router only — never advertise them from llama-server.
gguf_display_alias() {
  local path="${1:-}"
  local base
  base="$(basename "${path}" .gguf)"
  if [[ -z "${base}" || "${base}" == ".gguf" ]]; then
    echo "unknown"
    return 1
  fi
  case "${base}" in
    Bonsai-*|Ternary-Bonsai-*)
      printf '%s\n' "${base}"
      ;;
    Qwen_Qwen2.5-VL-*)
      echo "${base}" | sed -E 's/^Qwen_//; s/-(IQ[0-9]+_[A-Z0-9_]+|Q[0-9]+(_[A-Z0-9]+)*)$//'
      ;;
    *)
      echo "${base}" | sed -E 's/-(IQ[0-9]+_[A-Z0-9_]+|Q[0-9]+(_[A-Z0-9]+)*)$//'
      ;;
  esac
}

# Preferred --alias for a switch-model.sh shortcut (stable across Q4/Q5/Q6).
resolve_switch_alias_name() {
  local alias="$1"
  local path="${2:-}"
  case "${alias}" in
    code|coder) echo "Qwen2.5-Coder-7B-Instruct" ;;
    office|qwen) echo "Qwen2.5-7B-Instruct" ;;
    llama) echo "Meta-Llama-3.1-8B-Instruct" ;;
    vl|vision) echo "Qwen2.5-VL-7B-Instruct" ;;
    glm) echo "glm-4-9b-chat" ;;
    moe|qwen3moe) echo "Qwen3-30B-A3B" ;;
    glmflash|glm47) echo "GLM-4.7-Flash" ;;
    bonsai|bonsai8|bonsai-8) echo "Bonsai-8B-Q1_0" ;;
    bonsai4|bonsai-4) echo "Bonsai-4B-Q1_0" ;;
    bonsai17|bonsai-17|bonsai-1.7) echo "Bonsai-1.7B-Q1_0" ;;
    tbonsai|tbonsai8|tbonsai-8) echo "Ternary-Bonsai-8B-Q2_0_g64" ;;
    tbonsai4|tbonsai-4) echo "Ternary-Bonsai-4B-Q2_0_g64" ;;
    tbonsai17|tbonsai-17|tbonsai-1.7) echo "Ternary-Bonsai-1.7B-Q2_0_g64" ;;
    bonsai27|bonsai-27|bonsai-vl) echo "Bonsai-27B-Q1_0" ;;
    *) gguf_display_alias "${path}" ;;
  esac
}

detect_model_family() {
  local path="${1:-}"
  local base
  base="$(basename "${path}")"
  case "${base}" in
    Qwen_Qwen2.5-VL-*|Qwen2.5-VL-*)
      echo qwen2vl
      ;;
    Qwen2.5-Coder-*|Qwen2.5-7B-*)
      echo qwen2
      ;;
    Meta-Llama-3.1-*|Llama-3.1-*)
      echo llama
      ;;
    Qwen3-*-A[0-9]*B-*|Qwen3-30B-A3B-*)
      echo qwen3moe
      ;;
    glm-4.7-flash-*|GLM-4.7-Flash-*)
      echo glm47
      ;;
    glm-4-*|GLM-4-*)
      echo glm
      ;;
    Bonsai-27B-*|Ternary-Bonsai-27B-*|Ternary-Bonsai-2-27B-*)
      echo bonsaivl
      ;;
    Bonsai-*|Ternary-Bonsai-*)
      echo bonsai
      ;;
    *)
      echo unknown
      ;;
  esac
}

# GGUF train ctx from Bonsai size class (Qwen3 1.7/4B=32k, 8B=64k, 27B=262k).
bonsai_train_ctx() {
  local base
  base="$(basename "${1:-}")"
  case "${base}" in
    *27B*) echo 262144 ;;
    *8B*) echo 65536 ;;
    *) echo 32768 ;;
  esac
}

# Speculative draft decode is validated only for Qwen2.5-Coder-7B target + 0.5B draft.
supports_daily_spec() {
  local path="${1:-}"
  local base
  base="$(basename "${path}")"
  [[ "${base}" == Qwen2.5-Coder-7B-* ]]
}

# Resolve profile knobs into RES_* globals for the given family + profile name.
# Profiles: daily | daily-spec | long-gpu | long-ram
resolve_profile() {
  local family="$1"
  local profile="$2"
  local model_path="${3:-}"

  RES_CTX=""
  RES_CTK="q8_0"
  RES_CTV="q8_0"
  RES_KV_OFFLOAD="1"
  RES_ROPE_SCALING=""
  RES_ROPE_SCALE=""
  RES_YARN_ORIG_CTX=""
  RES_OVERRIDE_KV=""
  RES_SPEC_TYPE=""
  RES_SPEC_DRAFT_MODEL=""
  RES_SPEC_DRAFT_N_MAX=""
  RES_SPEC_DRAFT_NGL=""
  RES_NOTES=""

  case "${profile}" in
    daily|daily-spec|long-gpu|long-ram) ;;
    *)
      echo "Unknown profile: ${profile}" >&2
      return 1
      ;;
  esac

  # Spec only on Coder; callers should remap, but defend here.
  if [[ "${profile}" == "daily-spec" ]]; then
    if ! supports_daily_spec "${model_path}"; then
      echo "daily-spec is Qwen2.5-Coder-only; falling back to daily for $(basename "${model_path}")" >&2
      profile="daily"
    fi
  fi

  case "${family}" in
    qwen2)
      # Measured ladder on Coder Q5; same train-ctx / YaRN rules for Instruct.
      case "${profile}" in
        daily)
          RES_CTX=32768
          RES_NOTES="qwen2 native 32k"
          ;;
        daily-spec)
          RES_CTX=32768
          RES_SPEC_TYPE="draft-simple"
          RES_SPEC_DRAFT_MODEL="${DEFAULT_DRAFT_MODEL}"
          RES_SPEC_DRAFT_N_MAX=8
          RES_SPEC_DRAFT_NGL=999
          RES_NOTES="qwen2 native 32k + Coder-0.5B draft"
          ;;
        long-gpu)
          RES_CTX=65536
          RES_ROPE_SCALING="yarn"
          RES_ROPE_SCALE=2
          RES_YARN_ORIG_CTX=32768
          RES_OVERRIDE_KV="qwen2.context_length=int:65536"
          RES_NOTES="qwen2 YaRN×2 + override"
          ;;
        long-ram)
          RES_CTX=131072
          RES_KV_OFFLOAD=0
          RES_ROPE_SCALING="yarn"
          RES_ROPE_SCALE=4
          RES_YARN_ORIG_CTX=32768
          RES_OVERRIDE_KV="qwen2.context_length=int:131072"
          RES_NOTES="qwen2 YaRN×4 + RAM KV"
          ;;
      esac
      ;;
    qwen2vl)
      # Qwen2.5-VL GGUF: qwen2vl.context_length=128000. Do NOT use qwen2.* overrides.
      case "${profile}" in
        daily)
          RES_CTX=32768
          RES_NOTES="qwen2vl native (train 128000); 32k speed clip; text-only without mmproj"
          ;;
        daily-spec)
          RES_CTX=32768
          RES_NOTES="qwen2vl: daily-spec remapped to daily"
          ;;
        long-gpu)
          RES_CTX=65536
          RES_NOTES="qwen2vl native 64k; no YaRN / no qwen2 override"
          ;;
        long-ram)
          RES_CTX=128000
          RES_KV_OFFLOAD=0
          RES_NOTES="qwen2vl native 128000; KV in RAM"
          ;;
      esac
      ;;
    llama)
      # Llama-3.1 GGUF metadata: llama.context_length=131072. No YaRN ≤128k.
      case "${profile}" in
        daily)
          RES_CTX=32768
          RES_NOTES="llama native (train 131072); 32k speed window"
          ;;
        daily-spec)
          RES_CTX=32768
          RES_NOTES="llama: daily-spec remapped to daily"
          ;;
        long-gpu)
          RES_CTX=65536
          RES_NOTES="llama native 64k; no YaRN / no override"
          ;;
        long-ram)
          RES_CTX=131072
          RES_KV_OFFLOAD=0
          RES_NOTES="llama native 131072; KV in RAM"
          ;;
      esac
      ;;
    glm)
      # glm-4-9b-chat is chatglm; GGUF chatglm.context_length=131072.
      # Q4 weights ~5.8 GiB (~6.3 GB) — daily 16k so 8 GB VRAM has KV room. Q4 only on 2070.
      case "${profile}" in
        daily)
          RES_CTX=16384
          RES_NOTES="glm Q4-friendly 16k on 8GB; native rope"
          ;;
        daily-spec)
          RES_CTX=16384
          RES_NOTES="glm: daily-spec remapped to daily"
          ;;
        long-gpu)
          RES_CTX=32768
          RES_NOTES="glm native 32k on GPU (tight on 2070)"
          ;;
        long-ram)
          RES_CTX=65536
          RES_KV_OFFLOAD=0
          RES_NOTES="glm 64k RAM KV (train 131072; capped for host RAM)"
          ;;
      esac
      ;;
    bonsai)
      # Qwen3 1.7/4B train 32768; 8B train 65536. Native GGUF rope only — no CLI YaRN / qwen2.*.
      case "${profile}" in
        daily)
          RES_CTX=32768
          RES_NOTES="bonsai Qwen3 text; 32k speed; train=$(bonsai_train_ctx "${model_path}")"
          ;;
        daily-spec)
          RES_CTX=32768
          RES_NOTES="bonsai: daily-spec remapped to daily"
          ;;
        long-gpu)
          if [[ "$(bonsai_train_ctx "${model_path}")" -ge 65536 ]]; then
            RES_CTX=65536
            RES_NOTES="bonsai 8B native 64k; no YaRN / no override"
          else
            RES_CTX=32768
            RES_NOTES="bonsai 1.7/4B native 32k cap; no YaRN / no override"
          fi
          ;;
        long-ram)
          RES_KV_OFFLOAD=0
          if [[ "$(bonsai_train_ctx "${model_path}")" -ge 65536 ]]; then
            RES_CTX=65536
            RES_NOTES="bonsai 8B 64k RAM KV (train 64k)"
          else
            RES_CTX=32768
            RES_NOTES="bonsai 1.7/4B 32k RAM KV (train 32k)"
          fi
          ;;
      esac
      ;;
    bonsaivl)
      # qwen35 train 262144. Weights ~3.54 GiB + mmproj-Q8 ~0.59 GiB.
      # Hybrid attn (full_attention_interval=4 → 16/64 layers store n_ctx KV, ~32 KiB/tok q8)
      # keeps 32k GPU plausible on 8GB; still tight with mmproj + compute — no GPU smoke.
      # Cap long-ram at 64k (not 262k). Do not add CLI YaRN.
      case "${profile}" in
        daily)
          RES_CTX=16384
          RES_NOTES="Bonsai-27B VL Q1_0+mmproj-Q8; 16k on 8GB"
          ;;
        daily-spec)
          RES_CTX=16384
          RES_NOTES="bonsaivl: daily-spec remapped to daily"
          ;;
        long-gpu)
          RES_CTX=32768
          RES_NOTES="Bonsai-27B VL 32k GPU (tight: weights+mmproj+q8 KV; hybrid interval=4)"
          ;;
        long-ram)
          RES_CTX=65536
          RES_KV_OFFLOAD=0
          RES_NOTES="Bonsai-27B VL 64k RAM KV (train 262144; capped for 8GB/host)"
          ;;
      esac
      ;;
    qwen3moe)
      # Qwen3-30B-A3B Q4_K_M ~18.5 GB on 24 GB VRAM (3090). Native 262144 ctx — no YaRN, no override.
      # q8_0 KV ~96 KiB/token (48 layers x 4 KV heads x 128 dim): 32k ~= 3.0 GB.
      case "${profile}" in
        daily)
          RES_CTX=32768
          RES_NOTES="qwen3moe native 32k window; YaRN off, train 262144"
          ;;
        daily-spec)
          RES_CTX=32768
          RES_NOTES="qwen3moe: daily-spec remapped to daily"
          ;;
        long-gpu)
          RES_CTX=49152
          RES_NOTES="qwen3moe 48k GPU (weights 18.5 + q8 KV ~4.6 + compute; tight on 24 GB)"
          ;;
        long-ram)
          RES_CTX=65536
          RES_KV_OFFLOAD=0
          RES_NOTES="qwen3moe 64k RAM KV (~6 GB host; train 262144; capped for host RAM)"
          ;;
      esac
      ;;
    glm47)
      # GLM-4.7-Flash Q4_K_M 18.3 GB (HF size_label 64x2.6B MoE, 47 layers, hidden 2048,
      # MLA kv_lora_rank 512 + rope 64 -> KV ~576 elems/layer/token: q8_0 ~55 KiB/tok,
      # ~1.8 GB at 32k, ~3.5 GB at 64k). Native ctx 202752, rope base 1e6 — no YaRN.
      case "${profile}" in
        daily)
          RES_CTX=32768
          RES_NOTES="glm47 native 32k; MLA KV ~1.8 GB q8_0"
          ;;
        daily-spec)
          RES_CTX=32768
          RES_NOTES="glm47: daily-spec remapped to daily"
          ;;
        long-gpu)
          RES_CTX=65536
          RES_NOTES="glm47 64k GPU (18.3 weights + q8 KV ~3.5 GB; measure compute buffers)"
          ;;
        long-ram)
          RES_CTX=131072
          RES_KV_OFFLOAD=0
          RES_NOTES="glm47 128k RAM KV (~7 GB q8_0 on host; train 202752; tight on 8 GB host free)"
          ;;
      esac
      ;;
    *)
      # Unknown GGUF: keep Qwen-like CTX sizes but never emit qwen2 overrides.
      case "${profile}" in
        daily|daily-spec) RES_CTX=32768 ;;
        long-gpu) RES_CTX=65536 ;;
        long-ram) RES_CTX=131072; RES_KV_OFFLOAD=0 ;;
      esac
      RES_NOTES="unknown family; CTX only, no YaRN/override"
      ;;
  esac

  # Persist the profile name we actually applied (may differ from request if remapped).
  RES_PROFILE="${profile}"
}

profile_summary_line() {
  echo "CTX=${RES_CTX} CTK/CTV=${RES_CTK}/${RES_CTV} KV_OFFLOAD=${RES_KV_OFFLOAD} family_notes=${RES_NOTES}"
  if [[ -n "${RES_ROPE_SCALING}" ]]; then
    echo "RoPE=${RES_ROPE_SCALING}×${RES_ROPE_SCALE} yarn_orig=${RES_YARN_ORIG_CTX} OVERRIDE_KV=${RES_OVERRIDE_KV}"
  else
    echo "RoPE=native (no YaRN / no context_length override)"
  fi
  if [[ -n "${RES_SPEC_TYPE}" ]]; then
    echo "SPEC_TYPE=${RES_SPEC_TYPE} draft_n_max=${RES_SPEC_DRAFT_N_MAX} draft=${RES_SPEC_DRAFT_MODEL}"
  else
    echo "speculation=off"
  fi
}
