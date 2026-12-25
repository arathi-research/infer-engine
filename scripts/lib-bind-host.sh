# shellcheck shell=bash
# Shared bind-host helpers for infer-server scripts.
# Source from other scripts:  # shellcheck source=lib-bind-host.sh
#   source "$(dirname "$0")/lib-bind-host.sh"

detect_tailscale_ipv4() {
  local ip=""
  if command -v tailscale >/dev/null 2>&1; then
    ip="$(tailscale ip -4 2>/dev/null | head -n1 | tr -d '[:space:]' || true)"
  fi
  if [[ -z "${ip}" ]]; then
    ip="$(ip -4 -o addr show dev tailscale0 2>/dev/null | awk '{print $4}' | cut -d/ -f1 | head -n1 || true)"
  fi
  if [[ -z "${ip}" ]]; then
    echo "Could not detect Tailscale IPv4 (tailscale ip -4 / tailscale0)" >&2
    return 1
  fi
  printf '%s\n' "${ip}"
}

# Resolve HOST token to a concrete bind/connect address.
# Tokens: tailscale | auto-tailscale | tailscale0 → Tailscale IPv4
# Anything else is returned unchanged (e.g. 127.0.0.1, 0.0.0.0, literal IP).
resolve_bind_host() {
  local host="${1:-127.0.0.1}"
  case "${host}" in
    tailscale|auto-tailscale|tailscale0)
      detect_tailscale_ipv4
      ;;
    *)
      printf '%s\n' "${host}"
      ;;
  esac
}
