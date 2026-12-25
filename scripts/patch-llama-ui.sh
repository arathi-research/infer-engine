#!/usr/bin/env bash
# Stage a patched copy of the llama.cpp Web UI with the infer-server dark card
# (model + context rows beside the native GGUF pill).
# Re-run after rebuilding tools/ui (npm run build) so hashed assets stay in sync.
#
# Usage:
#   ./scripts/patch-llama-ui.sh
#   ./scripts/patch-llama-ui.sh --inject-only   # copy overlay + script tag only
#   LLAMA_UI_DIST=/path/to/dist UI_STATIC_PATH=/path/to/out ./scripts/patch-llama-ui.sh
#
# Then point llama-server at the staged dir:
#   STATIC_PATH=$HOME/app/infer-server/.ui-llama
#   (wired automatically by run-llama-server.sh when STATIC_PATH is set / default)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

LLAMA_UI_DIST="${LLAMA_UI_DIST:-$HOME/app/llama.cpp/build/tools/ui/dist}"
UI_STATIC_PATH="${UI_STATIC_PATH:-${ROOT_DIR}/.ui-llama}"
OVERLAY_SRC="${SCRIPT_DIR}/ui-overlays/context-profile.js"
OVERLAY_NAME="infer-context-profile.js"
MARKER_BEGIN="<!-- infer-context-profile -->"
MARKER_END="<!-- /infer-context-profile -->"

INJECT_ONLY=0
if [[ "${1:-}" == "--inject-only" ]]; then
  INJECT_ONLY=1
fi

if [[ ! -f "${OVERLAY_SRC}" ]]; then
  echo "missing overlay: ${OVERLAY_SRC}" >&2
  exit 1
fi

if [[ "${INJECT_ONLY}" -eq 0 ]]; then
  if [[ ! -d "${LLAMA_UI_DIST}" ]]; then
    echo "llama UI dist not found: ${LLAMA_UI_DIST}" >&2
    echo "Build it first: cd $HOME/app/llama.cpp/tools/ui && npm run build" >&2
    exit 1
  fi
  if [[ ! -f "${LLAMA_UI_DIST}/index.html" ]]; then
    echo "missing ${LLAMA_UI_DIST}/index.html" >&2
    exit 1
  fi

  mkdir -p "${UI_STATIC_PATH}"
  # Prefer rsync when available; fall back to cp -a for a full refresh.
  if command -v rsync >/dev/null 2>&1; then
    rsync -a --delete \
      --exclude "${OVERLAY_NAME}" \
      "${LLAMA_UI_DIST}/" "${UI_STATIC_PATH}/"
  else
    find "${UI_STATIC_PATH}" -mindepth 1 -maxdepth 1 ! -name "${OVERLAY_NAME}" -exec rm -rf {} +
    cp -a "${LLAMA_UI_DIST}/." "${UI_STATIC_PATH}/"
  fi
fi

if [[ ! -f "${UI_STATIC_PATH}/index.html" ]]; then
  echo "missing ${UI_STATIC_PATH}/index.html — run ./scripts/patch-llama-ui.sh first" >&2
  exit 1
fi

mkdir -p "${UI_STATIC_PATH}"
cp -f "${OVERLAY_SRC}" "${UI_STATIC_PATH}/${OVERLAY_NAME}"

INDEX="${UI_STATIC_PATH}/index.html"
python3 - "$INDEX" "${OVERLAY_NAME}" "${MARKER_BEGIN}" "${MARKER_END}" <<'PY'
import pathlib, sys

index_path = pathlib.Path(sys.argv[1])
overlay = sys.argv[2]
begin = sys.argv[3]
end = sys.argv[4]
text = index_path.read_text(encoding="utf-8")

snippet = (
    f"{begin}\n"
    f'<script src="./{overlay}?v=switch-progress-1" defer></script>\n'
    f"{end}"
)

if begin in text and end in text:
    pre, rest = text.split(begin, 1)
    _, post = rest.split(end, 1)
    text = pre.rstrip() + "\n" + snippet + post
elif "</body>" in text:
    text = text.replace("</body>", snippet + "\n</body>", 1)
else:
    text = text.rstrip() + "\n" + snippet + "\n"

index_path.write_text(text, encoding="utf-8")
print(f"patched {index_path}")
PY

echo "UI staged at ${UI_STATIC_PATH}"
echo "Set STATIC_PATH=${UI_STATIC_PATH} (default in run-llama-server.sh) and restart infer-qwen."
echo "Open http://127.0.0.1:8080/ — native pill is the loaded GGUF; our chevron opens Models + Contexts."
