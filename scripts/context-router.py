#!/usr/bin/env python3
"""OpenAI-compatible context router for infer-server.

Listens on loopback and/or Tailscale IPv4 :8090. Serves a one-click profile UI
at / (and /ui). Maps Cursor model ids to switch-context.sh profiles, serializes
profile switches (~10–30s restart), then proxies to llama-server (usually
127.0.0.1:8080 via loopback forward, or Tailscale IP directly).
One GPU-resident llama-server only — no dual loads.
"""

from __future__ import annotations

import fcntl
import hmac
import http.client
import selectors
import signal
import select
import socket
import stat
from contextlib import contextmanager
from pathlib import Path
import json
import logging
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional
from urllib.parse import urlsplit

from picker_library import GLIMMER_MODELS, LLAMACPP_MODELS, LOCAL_MODELS, local_available

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ENV_FILE = os.environ.get("ENV_FILE", os.path.join(ROOT_DIR, "infer-server.env"))
SWITCH_SCRIPT = os.environ.get(
    "SWITCH_CONTEXT_SCRIPT", os.path.join(ROOT_DIR, "scripts", "switch-context.sh")
)
SWITCH_MODEL_SCRIPT = os.environ.get(
    "SWITCH_MODEL_SCRIPT", os.path.join(ROOT_DIR, "scripts", "switch-model.sh")
)
SWITCH_ENGINE_SCRIPT = os.environ.get(
    "SWITCH_ENGINE_SCRIPT", os.path.join(ROOT_DIR, "scripts", "switch-engine.sh")
)
ENGINE_STATE_FILE = os.environ.get("ENGINE_STATE_FILE", os.path.join(ROOT_DIR, ".engine-state"))
SGLANG_CONFIG = os.environ.get("SGLANG_CONFIG", str(Path.home() / ".config/strata/sglang-quality.json"))
FALLBACK_CONFIG = os.environ.get("STRATA_FALLBACK_CONFIG", str(Path.home() / ".local/state/strata/launch/qwen3-8-flash-q2_0-128k.json"))
SGLANG_MODEL = "Qwen3.8-27B-EXL3-SC-4.00bpw-H5"
IQ3_ALIAS = "strata-iq3"
IQ3_PRESET = "Qwen3.8-Flash-IQ3_XXS-128K"
IQ3_MODEL = "qwen3.8-flash-next-iq3_xxs"
_IQ3_EVIDENCE_SOCKET = f"/run/user/{os.getuid()}/iq3-bench-evidence.sock"
_IQ3_EVIDENCE_BACKEND_PORT, _IQ3_EVIDENCE_PICKER_PORT = 8080, 8090
MODELS_DIR = os.environ.get("MODELS_DIR", str(Path.home() / "app/models"))
LISTEN_HOST = os.environ.get("ROUTER_HOST", "tailscale+loopback")
LISTEN_PORT = int(os.environ.get("ROUTER_PORT", "8090"))
UPSTREAM = os.environ.get("UPSTREAM_BASE", "http://127.0.0.1:8080").rstrip("/")
LOCAL_UPSTREAM = "http://127.0.0.1:8080"
SWITCH_TIMEOUT_S = int(os.environ.get("SWITCH_TIMEOUT_S", "180"))
ENGINE_SWITCH_TIMEOUT_S = int(os.environ.get("ENGINE_SWITCH_TIMEOUT_S", "900"))
# UI-facing expected duration hints (status line / overlay). Hard timeout
# remains ENGINE_SWITCH_TIMEOUT_S / SWITCH_TIMEOUT_S.
ENGINE_SWITCH_EXPECTED_S = int(os.environ.get("ENGINE_SWITCH_EXPECTED_S", "120"))
SWITCH_EXPECTED_S = int(os.environ.get("SWITCH_EXPECTED_S", "45"))


def detect_tailscale_ipv4() -> str:
    """Return this host's Tailscale IPv4 (tailscale CLI or tailscale0)."""
    try:
        out = subprocess.check_output(
            ["tailscale", "ip", "-4"], stderr=subprocess.DEVNULL, text=True
        )
        ip = out.strip().splitlines()[0].strip() if out.strip() else ""
        if ip:
            return ip
    except (FileNotFoundError, subprocess.CalledProcessError, IndexError):
        pass
    try:
        out = subprocess.check_output(
            ["ip", "-4", "-o", "addr", "show", "dev", "tailscale0"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        # Parse the interface address returned by ip.
        for tok in out.split():
            if "/" in tok and tok[0].isdigit():
                return tok.split("/", 1)[0]
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    raise RuntimeError(
        "Could not detect Tailscale IPv4 (tailscale ip -4 / tailscale0)"
    )


def resolve_listen_hosts(spec: str) -> List[str]:
    """Expand ROUTER_HOST tokens into one or more bind addresses."""
    raw = (spec or "127.0.0.1").strip()
    key = raw.lower().replace(" ", "")
    if key in ("tailscale", "auto-tailscale", "tailscale0"):
        return [detect_tailscale_ipv4()]
    if key in (
        "tailscale+loopback",
        "tailscale+localhost",
        "loopback+tailscale",
        "localhost+tailscale",
    ):
        return ["127.0.0.1", detect_tailscale_ipv4()]
    if "," in raw:
        hosts: List[str] = []
        for part in raw.split(","):
            hosts.extend(resolve_listen_hosts(part.strip()))
        # de-dupe preserve order
        seen = set()
        out: List[str] = []
        for h in hosts:
            if h not in seen:
                seen.add(h)
                out.append(h)
        return out
    return [raw]

MODEL_TO_PROFILE = {
    "gpt-4o-mini": "daily",
    "gpt-4o-mini-spec": "daily-spec",
    "gpt-4o-mini-long": "long-gpu",
    "gpt-4o-mini-long-ram": "long-ram",
}

PROFILES = ("daily", "daily-spec", "long-gpu", "long-ram")

PROFILE_META = {
    "daily": {"label": "Daily", "hint": "32k · fast", "n_ctx": 32768},
    "daily-spec": {"label": "Daily Spec", "hint": "32k · draft 0.5B", "n_ctx": 32768},
    "long-gpu": {"label": "Long GPU", "hint": "64k", "n_ctx": 65536},
    "long-ram": {"label": "Long RAM", "hint": "128k · slow", "n_ctx": 131072},
}

# Canonical switch-model.sh aliases accepted by POST /switch-model.
ALIAS_CANONICAL = {
    "moe": "moe",
    "qwen3moe": "moe",
    "glmflash": "glmflash",
    "glm47": "glmflash",
    # Legacy 2070 aliases (CLI / restore; not in UI_MODELS).
    "llama": "llama",
    "glm": "glm",
    "bonsai": "bonsai-8",
    "bonsai8": "bonsai-8",
    "bonsai-8": "bonsai-8",
    "bonsai4": "bonsai-4",
    "bonsai-4": "bonsai-4",
    "bonsai17": "bonsai-1.7",
    "bonsai-17": "bonsai-1.7",
    "bonsai-1.7": "bonsai-1.7",
    "tbonsai": "tbonsai-8",
    "tbonsai8": "tbonsai-8",
    "tbonsai-8": "tbonsai-8",
    "tbonsai4": "tbonsai-4",
    "tbonsai-4": "tbonsai-4",
    "tbonsai17": "tbonsai-1.7",
    "tbonsai-17": "tbonsai-1.7",
    "tbonsai-1.7": "tbonsai-1.7",
    "bonsai27": "bonsai-27",
    "bonsai-27": "bonsai-27",
    "bonsai-vl": "bonsai-27",
}

# Compact picker on :8080 / :8090 — only GGUFs actually under MODELS_DIR.
# Legacy 2070 aliases stay CLI-only via ALIAS_CANONICAL (when restored).
UI_MODELS = (
    "moe",
    "glmflash",
)

MODEL_META = {
    "moe": {
        "label": "Qwen3 MoE",
        "hint": "18G Q4 · 30B-A3B · daily driver",
        "role": "daily",
    },
    "glmflash": {
        "label": "GLM-Flash",
        "hint": "18G Q4 · 4.7 Flash · premium",
        "role": "premium",
    },
    "llama": {"label": "Llama 3.1", "hint": "8B instruct", "role": "legacy"},
    "glm": {"label": "GLM-4", "hint": "9B chat", "role": "legacy"},
    "bonsai-8": {"label": "Bonsai 8", "hint": "fast tiny", "role": "legacy"},
    "bonsai-4": {"label": "Bonsai 4", "hint": "tiny", "role": "legacy"},
    "bonsai-1.7": {"label": "Bonsai 1.7", "hint": "tiny", "role": "legacy"},
    "tbonsai-8": {"label": "T-Bonsai 8", "hint": "ternary tiny", "role": "legacy"},
    "tbonsai-4": {"label": "T-Bonsai 4", "hint": "ternary tiny", "role": "legacy"},
    "tbonsai-1.7": {"label": "T-Bonsai 1.7", "hint": "ternary tiny", "role": "legacy"},
    "bonsai-27": {"label": "Bonsai 27 VL", "hint": "vision", "role": "legacy"},
}

# Named one-click compositions. Strata rows stop infer and launch Strata
# (and reverse). Only advertise packs that exist on this machine.
UI_PRESETS = (
    {
        "id": "sglang-quality",
        "label": "Stock SC4 · 128K",
        "hint": "Optional coding preset · 131072 · 1 slot · text/tools qualified · vision unqualified",
        "engine": "sglang",
        "alias": None,
        "profile": None,
    },
    {
        "id": "agent-daily",
        "label": "Agent daily",
        "hint": "MoE · 32k · infer",
        "engine": "infer",
        "alias": "moe",
        "profile": "daily",
    },
    {
        "id": "agent-long",
        "label": "Agent long",
        "hint": "MoE · 48k GPU · infer",
        "engine": "infer",
        "alias": "moe",
        "profile": "long-gpu",
    },
    {
        "id": "glm-premium",
        "label": "GLM premium",
        "hint": "Flash · 32k · infer",
        "engine": "infer",
        "alias": "glmflash",
        "profile": "daily",
    },
    {
        "id": "glm-long",
        "label": "GLM long",
        "hint": "Flash · long-gpu · infer",
        "engine": "infer",
        "alias": "glmflash",
        "profile": "long-gpu",
    },
    {
        "id": "strata-coder",
        "label": "Strata Coder128",
        "hint": "Flash-Next IQ1_M · 128k · stops infer",
        "engine": "strata",
        "strata_preset": "Coder128",
        "alias": None,
        "profile": None,
    },
    {
        "id": "strata-flash",
        "label": "Strata Flash-Next",
        "hint": "Speed fallback · Q2_0 · 128k · vision · 3 slots",
        "engine": "strata",
        "strata_preset": "Qwen3.8-Flash-Q2_0-128K",
        "alias": None,
        "profile": None,
    },
    {
        "id": IQ3_ALIAS,
        "label": "Strata IQ3_XXS · 128K",
        "hint": "Default for bare Strata selection · IQ3_XXS · 3 × 131072 tokens · chat alias strata-iq3",
        "engine": "strata",
        "strata_preset": IQ3_PRESET,
    },
    *LOCAL_MODELS.values(),
)

PRESET_BY_ID = {p["id"]: p for p in UI_PRESETS}

# Clean short aliases -> canonical LOCAL_MODELS keys (100% backward compatible).
GLIMMER_SOLO, GLIMMER_DUO = GLIMMER_MODELS
LOCAL_MODEL_ALIASES = {
    "glimmer-solo": GLIMMER_SOLO,
    "glimmer-duo": GLIMMER_DUO,
    "qwen4-coder": "qwen4-strata-4x128k",
    "qwen4-duo": "qwen4-strata-2x128k",
    "qwen4-256k": "qwen4-strata-256k",
    "qwen4-solo": "qwen4-strata",
    "qwen4-fallback": "qwen4-35b-a3b",
    "qwen4-fallback-256k": "qwen4-35b-a3b-256k",
}
CANONICAL_TO_ALIAS = {
    canonical: alias for alias, canonical in LOCAL_MODEL_ALIASES.items()
}

LOCAL_MODEL_META = {
    GLIMMER_SOLO: {
        "group": "glimmer",
        "backend": "llama.cpp",
        "badge": "Boot Default",
        "summary": "Use one long coding session. Occasional subagents take turns on the same slot.",
        "speed": "DFlash-2",
        "best_for": "Coding and sequential subagents",
    },
    GLIMMER_DUO: {
        "group": "glimmer",
        "backend": "llama.cpp",
        "badge": "Two sessions",
        "summary": "Keep two conversations resident with separate prompt caches. Cold prompts can still queue.",
        "speed": "n-gram 4/8",
        "best_for": "Two independent long sessions",
    },
    "qwen4-strata-4x128k": {
        "group": "qwen4",
        "badge": "Parallel · 4×128K",
        "summary": "4 parallel 128K slots for OMP subagents · 8 RAM prefix-cache slots · auto prefix reuse",
        "speed": "~320 tok/s agg · ~301 solo",
        "best_for": "Parallel coding & subagents",
    },
    "qwen4-strata-2x128k": {
        "group": "qwen4",
        "badge": "Fast Pair · 100% VRAM",
        "summary": "2 parallel 128K slots · 100% GPU-resident experts · 8 RAM prefix-cache slots",
        "speed": "~163 tok/s ea · ~326 agg",
        "best_for": "Fast 2-agent parallel workflows",
    },
    "qwen4-strata-256k": {
        "group": "qwen4",
        "badge": "256K fallback",
        "summary": "Single 256K context window on Strata UD-IQ4_XS + MTP Q4_0 (Dec 7) · spec 4 for large repos & long sessions",
        "speed": "Strata UD-IQ4_XS + MTP Q4_0 (Dec 7) · spec 4",
        "best_for": "Deep 256K repo context",
    },
    "qwen4-strata": {
        "group": "qwen4",
        "badge": "Solo · 1×128K",
        "summary": "Single 128K slot on Strata UD-IQ4_XS + MTP with full per-stream memory headroom",
        "speed": "Strata UD-IQ4_XS + MTP",
        "best_for": "Single-stream interactive coding",
    },
    "qwen4-35b-a3b": {
        "group": "qwen4",
        "badge": "Fallback · llama.cpp",
        "summary": "llama.cpp Q4_K_M 1×128K fallback with CPU/GPU MoE offload",
        "speed": "llama.cpp Q4_K_M · 1×128K",
        "best_for": "Proven fallback",
    },
    "qwen4-35b-a3b-256k": {
        "group": "qwen4",
        "badge": "Fallback · 256K",
        "summary": "llama.cpp Q4_K_M 1×256K fallback with extended context window",
        "speed": "llama.cpp Q4_K_M · 1×256K",
        "best_for": "Long-context llama.cpp fallback",
    },
}


def resolve_local_alias(name: object) -> Optional[str]:
    """Map a short alias or canonical local model ID to its canonical LOCAL_MODELS key."""
    if not isinstance(name, str):
        return None
    canonical = LOCAL_MODEL_ALIASES.get(name, name)
    return canonical if canonical in LOCAL_MODELS else None


_vram_lock = threading.Lock()
_vram_cache_at: float = 0.0
_vram_cache_val: Optional[dict] = None
_VRAM_CACHE_TTL_S = 2.0


def gpu_vram_snapshot() -> Optional[dict]:
    """Lightweight cached GPU VRAM telemetry (2s TTL; returns None on error/timeout)."""
    global _vram_cache_at, _vram_cache_val
    now = time.monotonic()
    with _vram_lock:
        if _vram_cache_at > 0.0 and (now - _vram_cache_at) < _VRAM_CACHE_TTL_S:
            return dict(_vram_cache_val) if _vram_cache_val is not None else None
    result: Optional[dict] = None
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.free,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=True,
        )
        line = (proc.stdout or "").strip().splitlines()[0]
        parts = [int(part.strip()) for part in line.split(",")]
        if len(parts) >= 3 and parts[2] > 0:
            result = {
                "used_mib": parts[0],
                "free_mib": parts[1],
                "total_mib": parts[2],
            }
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        result = None
    with _vram_lock:
        _vram_cache_at = time.monotonic()
        _vram_cache_val = result
        return dict(result) if result is not None else None

# First existing candidate wins (same order as switch-model.sh).
MODEL_FILES = {
    "moe": (
        "Qwen3-30B-A3B-Q4_K_M.gguf",
        "Qwen3-30B-A3B-Q5_K_M.gguf",
    ),
    "glmflash": (
        "GLM-4.7-Flash-Q4_K_M.gguf",
        "glm-4.7-flash-Q4_K_M.gguf",
    ),
    "llama": (
        "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "Meta-Llama-3.1-8B-Instruct-Q5_K_M.gguf",
        "Meta-Llama-3.1-8B-Instruct-Q6_K.gguf",
    ),
    "glm": (
        "glm-4-9b-chat-Q4_K_M.gguf",
        "glm-4-9b-chat-Q5_K_M.gguf",
        "glm-4-9b-chat-Q6_K.gguf",
    ),
    "bonsai-8": ("Bonsai-8B-Q1_0.gguf",),
    "bonsai-4": ("Bonsai-4B-Q1_0.gguf",),
    "bonsai-1.7": ("Bonsai-1.7B-Q1_0.gguf",),
    "tbonsai-8": ("Ternary-Bonsai-8B-Q2_0_g64.gguf",),
    "tbonsai-4": ("Ternary-Bonsai-4B-Q2_0_g64.gguf",),
    "tbonsai-1.7": ("Ternary-Bonsai-1.7B-Q2_0_g64.gguf",),
    "bonsai-27": ("Bonsai-27B-Q1_0.gguf",),
}

PATH_ALIAS_PREFIXES = (
    ("Qwen3-30B-A3B-", "moe"),
    ("GLM-4.7-Flash-", "glmflash"),
    ("glm-4.7-flash-", "glmflash"),
    ("Meta-Llama-3.1-8B-", "llama"),
    ("Llama-3.1-8B-", "llama"),
    ("glm-4-9b-", "glm"),
    ("Bonsai-27B-", "bonsai-27"),
    ("Ternary-Bonsai-27B-", "bonsai-27"),
    ("Ternary-Bonsai-8B-", "tbonsai-8"),
    ("Ternary-Bonsai-4B-", "tbonsai-4"),
    ("Ternary-Bonsai-1.7B-", "tbonsai-1.7"),
    ("Bonsai-8B-", "bonsai-8"),
    ("Bonsai-4B-", "bonsai-4"),
    ("Bonsai-1.7B-", "bonsai-1.7"),
)

PICKER_TEMPLATE = Path(__file__).with_name("picker.html")

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "content-length",
    "host",
}

log = logging.getLogger("context-router")

_switch_lock = threading.Lock()
_in_flight_target: Optional[str] = None
_in_flight_cond = threading.Condition(_switch_lock)

# Live switch progress for GET /status (safe to read without _switch_lock).
_progress_lock = threading.Lock()
_progress: dict = {
    "stage": None,
    "detail": "",
    "target": None,
    "started_at": None,
    "expected_s": None,
    "error": None,
}
_ui_pending_target: Optional[str] = None
_STAGE_RE = re.compile(
    r"^stage=([A-Za-z0-9_-]+)(?:\s+detail=(.*))?$"
)


def _set_progress(
    *,
    stage: Optional[str] = None,
    detail: Optional[str] = None,
    target: Optional[str] = None,
    expected_s: Optional[int] = None,
    error: Optional[str] = None,
    clear: bool = False,
) -> None:
    with _progress_lock:
        if clear:
            _progress["stage"] = None
            _progress["detail"] = ""
            _progress["target"] = None
            _progress["started_at"] = None
            _progress["expected_s"] = None
            _progress["error"] = None
            return
        if stage is not None:
            _progress["stage"] = stage
        if detail is not None:
            _progress["detail"] = detail
        if target is not None:
            _progress["target"] = target
            if _progress["started_at"] is None:
                _progress["started_at"] = time.time()
        if expected_s is not None:
            _progress["expected_s"] = expected_s
        if error is not None:
            _progress["error"] = error


def _progress_snapshot() -> dict:
    with _progress_lock:
        started = _progress.get("started_at")
        elapsed = None
        if isinstance(started, (int, float)):
            elapsed = round(max(0.0, time.time() - float(started)), 1)
        return {
            "stage": _progress.get("stage"),
            "detail": _progress.get("detail") or "",
            "target": _progress.get("target"),
            "started_at": started,
            "expected_s": _progress.get("expected_s"),
            "elapsed_s": elapsed,
            "error": _progress.get("error"),
        }


def _parse_stage_line(line: str) -> None:
    m = _STAGE_RE.match(line.strip())
    if not m:
        return
    stage = m.group(1)
    detail = (m.group(2) or "").strip()
    _set_progress(stage=stage, detail=detail)


def _run_script_with_stages(
    args: list[str],
    *,
    label: str,
    timeout_s: int,
    initial_stage: str,
    initial_detail: str,
    request_driven: bool = False,
) -> None:
    """Run a switch script, streaming stdout for stage=* lines."""
    log.info("switching → %s (timeout=%ss)", label, timeout_s)
    t0 = time.monotonic()
    _set_progress(stage=initial_stage, detail=initial_detail, target=label)
    try:
        proc = subprocess.Popen(
            args,
            cwd=ROOT_DIR,
            env={**os.environ, "PICKER_REQUEST": "1"} if request_driven else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            start_new_session=True,
        )
    except OSError as exc:
        raise RuntimeError(f"{label} failed to start: {exc}") from exc

    output_tail = ""
    pending = b""
    finished = False
    assert proc.stdout is not None
    selector = selectors.DefaultSelector()
    try:
        os.set_blocking(proc.stdout.fileno(), False)
        selector.register(proc.stdout, selectors.EVENT_READ)
        stdout_open = True
        deadline = t0 + timeout_s
        while stdout_open or proc.poll() is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"{label} timed out after {timeout_s}s")
            # Poll the process too: EOF need not imply exit, and a descendant
            # can retain the pipe after the leader exits. Neither defeats the
            # deadline, even when output is silent or lacks a trailing newline.
            for key, _ in selector.select(min(remaining, 0.25)):
                try:
                    chunk = os.read(key.fd, 65536)
                except BlockingIOError:
                    continue
                if not chunk:
                    selector.unregister(proc.stdout)
                    stdout_open = False
                    if pending:
                        _parse_stage_line(pending.decode("utf-8", errors="replace"))
                        pending = b""
                    continue
                output_tail = (output_tail + chunk.decode("utf-8", errors="replace"))[-2000:]
                pending += chunk
                while b"\n" in pending:
                    line, _, pending = pending.partition(b"\n")
                    _parse_stage_line(line.decode("utf-8", errors="replace"))
                # Stage records are short; keep unterminated diagnostic output
                # bounded without waiting for the child to finish its line.
                pending = pending[-65536:]
        finished = True
    finally:
        selector.close()
        proc.stdout.close()
        if not finished or proc.returncode != 0:
            # This is our new session/process group, never an arbitrary engine.
            # Terminate a waiting flock/systemctl child as well as its shell.
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                log.error("switch process did not reap after bounded group cleanup")

    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        tail = output_tail.strip()
        raise RuntimeError(
            f"{label} failed rc={proc.returncode} after {elapsed:.1f}s: {tail}"
        )
    log.info("switch → %s done in %.1fs", label, elapsed)


def env_get(key: str) -> Optional[str]:
    if not os.path.isfile(ENV_FILE):
        return None
    pat = re.compile(rf"^\s*{re.escape(key)}=(.*)$")
    with open(ENV_FILE, encoding="utf-8") as fh:
        for line in fh:
            m = pat.match(line.rstrip("\n"))
            if m:
                return m.group(1)
    return None


def current_profile() -> str:
    return env_get("CONTEXT_PROFILE") or "daily"


def current_n_ctx() -> Optional[int]:
    """Prefer live llama-server slot size; fall back to env / profile meta."""
    try:
        with urllib.request.urlopen(f"{UPSTREAM}/props", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        n = data.get("default_generation_settings", {}).get("n_ctx")
        if isinstance(n, int):
            return n
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, KeyError):
        pass
    raw = env_get("CTX")
    if raw and raw.isdigit():
        return int(raw)
    meta = PROFILE_META.get(current_profile())
    return meta["n_ctx"] if meta else None


def canonicalize_alias(alias: str) -> Optional[str]:
    return ALIAS_CANONICAL.get(alias)


def current_model_alias() -> str:
    path = env_get("MODEL_PATH") or ""
    base = os.path.basename(path)
    for prefix, alias in PATH_ALIAS_PREFIXES:
        if base.startswith(prefix):
            return alias
    return "unknown"


def model_on_disk(alias: str) -> bool:
    for name in MODEL_FILES.get(alias, ()):
        if os.path.isfile(os.path.join(MODELS_DIR, name)):
            if alias == "bonsai-27":
                return os.path.isfile(
                    os.path.join(MODELS_DIR, "Bonsai-27B-mmproj-Q8_0.gguf")
                )
            return True
    return False


def ui_models_payload() -> list:
    rows = []
    for mid in UI_MODELS:
        meta = MODEL_META.get(mid, {"label": mid, "hint": ""})
        rows.append(
            {
                "id": mid,
                "label": meta["label"],
                "hint": meta["hint"],
                "role": meta.get("role") or "",
                "on_disk": model_on_disk(mid),
            }
        )
    return rows


def ui_presets_payload() -> list:
    rows = []
    for p in UI_PRESETS:
        if p["engine"] == "sglang" and not os.path.isfile(SGLANG_CONFIG):
            continue
        row = {
            "id": p["id"],
            "label": p["label"],
            "hint": p["hint"],
            "engine": p["engine"],
            "group": p["engine"],
            "parallel": 1,
        }
        if p.get("alias"):
            row["alias"] = p["alias"]
        if p.get("profile"):
            row["profile"] = p["profile"]
        if p.get("strata_preset"):
            row["strata_preset"] = p["strata_preset"]
        if p["engine"] == "sglang":
            row["context"] = 131072
            row["badge"] = "SGLang · 1×128K"
            row["speed"] = "EXL3 SC 4.00 bpw"
            row["best_for"] = "Dense 27B text & tools"
        elif p["engine"] == "strata":
            row["context"] = 131072
            row["parallel"] = 3 if p["id"] in (IQ3_ALIAS, "strata-flash") else 1
            if p["id"] == IQ3_ALIAS:
                row["badge"] = "Vision · 3×128K"
                row["speed"] = "IQ3_XXS · 3 slots"
                row["best_for"] = "Vision + concurrent sessions"
            elif p["id"] == "strata-flash":
                row["badge"] = "Speed Fallback · Vision"
                row["speed"] = "Q2_0 · 3 slots"
                row["best_for"] = "Fast vision fallback"
        elif p["engine"] == "local":
            row.update(
                available=bool(local_available(p["id"])),
                context=p["context"],
                parallel=int(p.get("parallel", 1)),
                strata_preset=p["id"],
            )
            short_alias = CANONICAL_TO_ALIAS.get(p["id"])
            if short_alias:
                row["alias"] = short_alias
            meta = LOCAL_MODEL_META.get(p["id"])
            if meta:
                row.update(meta)
        rows.append(row)
    return rows



def served_ui_html() -> str:
    """Seed the disconnected picker from the same catalog as /status."""
    seeds = {
        "__UI_PRESETS_JSON__": ui_presets_payload(),
        "__UI_MODELS_JSON__": ui_models_payload(),
    }
    # Escape '<' in JSON, including filenames, before embedding in a script.
    return re.sub(r"__(?:UI_PRESETS|UI_MODELS)_JSON__",
                  lambda m: json.dumps(seeds[m[0]], separators=(",", ":")).replace("<", "\\u003c"),
                  PICKER_TEMPLATE.read_text(encoding="utf-8"))


def parse_engine_status() -> dict:
    """Read live ownership, never promote persisted selection into liveness."""
    out = {"engine": "none", "strata_preset": ""}
    if not os.path.isfile(SWITCH_ENGINE_SCRIPT):
        return out
    try:
        proc = subprocess.run(
            [SWITCH_ENGINE_SCRIPT, "status"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            timeout=12,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        log.exception("switch-engine.sh status failed")
        return out
    if proc.returncode != 0:
        return out
    for line in (proc.stdout or "").splitlines():
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if key == "engine" and val in ("infer", "strata", "sglang", "local", "none"):
            out["engine"] = val
        elif key in ("strata_preset", "selected_engine", "selected_strata_preset"):
            out[key] = val
    if out["engine"] == "local":
        try:
            local_generation(out["strata_preset"])
        except ConnectionError:
            out.update(engine="none", strata_preset="")
    return out


def active_preset_id(engine: str, strata_preset: str, model: str, profile: str) -> str:
    if engine == "local":
        return strata_preset if strata_preset in LOCAL_MODELS else ""
    if engine == "sglang":
        return "sglang-quality"
    if engine != "infer" and engine != "strata":
        return ""
    if engine == "strata":
        for p in UI_PRESETS:
            if p["engine"] == "strata" and p.get("strata_preset") == strata_preset:
                return p["id"]
        return ""
    for p in UI_PRESETS:
        if (
            p["engine"] == "infer"
            and p.get("alias") == model
            and p.get("profile") == profile
        ):
            return p["id"]
    return ""


def family_context_options() -> dict:
    """Family-aware context rows from switch-context.sh options (lib-model-profiles)."""
    try:
        proc = subprocess.run(
            [SWITCH_SCRIPT, "options"],
            cwd=ROOT_DIR,
            capture_output=True,
            text=True,
            timeout=8,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            if isinstance(data, dict) and isinstance(data.get("profiles"), list):
                return data
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError, ValueError):
        log.exception("switch-context.sh options failed")
    return {
        "family": env_get("MODEL_FAMILY") or "unknown",
        "profiles": [
            {"id": pid, **PROFILE_META[pid], "available": True, "reason": ""}
            for pid in PROFILES
        ],
    }


def status_payload() -> dict:
    # ensure_profile / ensure_model hold _switch_lock for the whole switch.
    # Status must stay responsive for the UI, so never block on that lock.
    global _ui_pending_target
    acquired = _switch_lock.acquire(blocking=False)
    try:
        if acquired:
            busy = _in_flight_target is not None or _ui_pending_target is not None
            switching_to = _in_flight_target or _ui_pending_target
        else:
            busy = True
            switching_to = _in_flight_target or _ui_pending_target
    finally:
        if acquired:
            _switch_lock.release()
    prog = _progress_snapshot()
    # Prefer live progress target when present (more specific than lock label).
    if busy and prog.get("target") and not switching_to:
        switching_to = prog["target"]
    profile = current_profile()
    model = current_model_alias()
    # During a switch, skip slow subprocess probes so /status stays snappy.
    if busy:
        opts = {
            "family": env_get("MODEL_FAMILY") or "",
            "profiles": [
                {"id": pid, **PROFILE_META[pid], "available": True, "reason": ""}
                for pid in PROFILES
            ],
        }
        eng = {"engine": "none", "strata_preset": ""}
        n_ctx = None
        raw_ctx = env_get("CTX")
        if raw_ctx and raw_ctx.isdigit():
            n_ctx = int(raw_ctx)
    else:
        opts = family_context_options()
        eng = parse_engine_status()
        n_ctx = current_n_ctx() if eng.get("engine") == "infer" else None
    engine = eng.get("engine") or "none"
    strata_preset = eng.get("strata_preset") or ""
    selected = persisted_selection()
    if engine == "sglang":
        n_ctx = 131072
        model = SGLANG_MODEL
    active_preset = active_preset_id(engine, strata_preset, model, profile)
    payload = {
        "profile": profile,
        "n_ctx": n_ctx,
        "busy": busy,
        "switching_to": switching_to,
        "family": opts.get("family") or env_get("MODEL_FAMILY") or "",
        "profiles": opts.get("profiles") or [],
        "model": model,
        "model_id": SGLANG_MODEL if engine == "sglang" else (env_get("MODEL_ALIAS") or ""),
        "models": ui_models_payload(),
        "presets": ui_presets_payload(),
        "engine": engine,
        "selected_engine": selected.get("ENGINE", ""),
        "selected_strata_preset": selected.get("STRATA_PRESET", ""),
        "strata_preset": strata_preset,
        "preset": active_preset,
        "active_preset": active_preset or None,
        "active_alias": None,
        "gpu_vram": gpu_vram_snapshot(),
        "switch_stage": prog.get("stage"),
        "switch_detail": prog.get("detail") or "",
        "switch_elapsed_s": prog.get("elapsed_s"),
        "switch_expected_s": prog.get("expected_s"),
        "switch_error": prog.get("error"),
    }
    if engine == "sglang":
        payload.update(profile=None, family="sglang", slots=1,
                       text_qualified=True, tools_qualified=True, vision_qualified=False)
    elif engine == "local":
        local_meta = LOCAL_MODELS.get(strata_preset, {})
        payload.update(
            profile=None,
            family="glimmer" if strata_preset in GLIMMER_MODELS else "local",
            model=strata_preset,
            model_id=strata_preset,
            n_ctx=local_meta.get("context"),
            slots=int(local_meta.get("parallel", 1)),
            active_alias=CANONICAL_TO_ALIAS.get(strata_preset),
            active_preset=strata_preset or None,
        )
    elif engine == "strata" and strata_preset == IQ3_PRESET:
        payload.update(profile=None, family="strata", model=IQ3_ALIAS,
                       model_id=IQ3_MODEL, n_ctx=131072, slots=3)
    return payload


def run_switch(profile: str, *, request: bool = False) -> None:
    """Run switch-context.sh; raises on failure / timeout."""
    _run_script_with_stages(
        [SWITCH_SCRIPT, profile],
        label=f"context:{profile}",
        timeout_s=SWITCH_TIMEOUT_S,
        initial_stage="switching_context",
        initial_detail=f"restarting infer profile={profile} (~10–40s)",
        request_driven=request,
    )


def run_switch_engine(target: str, strata_preset: str, *, request: bool = False) -> None:
    """Run an explicit operator handoff or non-recovering SGLang selection."""
    if target == "strata":
        args = [SWITCH_ENGINE_SCRIPT, "strata", strata_preset]
        label = f"strata:{strata_preset}"
        detail = (
            f"Strata {strata_preset} — expect ~30–120s "
            "(stop infer → load model → /health)"
        )
        initial = "stopping_infer"
    elif target == "local":
        args = [SWITCH_ENGINE_SCRIPT, "local", strata_preset]
        label = strata_preset
        detail = f"loading {LOCAL_MODELS[strata_preset]['label']}"
        initial = "launching_local"
    elif target == "infer":
        args = [SWITCH_ENGINE_SCRIPT, "infer"]
        label = "infer"
        detail = "returning to infer (~10–40s)"
        initial = "stopping_strata"
    elif target == "sglang":
        args = [SWITCH_ENGINE_SCRIPT, "sglang-request" if request else "sglang"]
        label = "sglang-quality"
        detail = "selecting measured SGLang runtime"
        initial = "launching_sglang"
    else:
        raise ValueError(f"unknown engine {target!r}")
    _set_progress(expected_s=ENGINE_SWITCH_EXPECTED_S)
    _run_script_with_stages(
        args,
        label=label,
        timeout_s=ENGINE_SWITCH_TIMEOUT_S,
        initial_stage=initial,
        initial_detail=detail,
    )


def ensure_engine(target: str, strata_preset: str = "", *, request: bool = False) -> None:
    """Serialize engine handoffs on the same lock as model/context switches."""
    global _in_flight_target

    if target not in ("infer", "strata", "sglang", "local"):
        raise ValueError(f"unknown engine {target!r}")
    if target == "strata" and not strata_preset:
        raise ValueError("strata_preset required when engine=strata")
    if target == "local" and strata_preset not in LOCAL_MODELS:
        raise ValueError("unknown local preset")

    flight = (
        f"engine:{target}:{strata_preset}" if target in ("strata", "local") else f"engine:{target}"
    )

    with _in_flight_cond:
        while True:
            eng = parse_engine_status()
            cur = eng.get("engine") or "none"
            cur_preset = eng.get("strata_preset") or ""
            if request and (cur == "local" or persisted_selection().get("ENGINE") == "local"):
                raise ConnectionError("A local preset is selected; switch presets explicitly")
            if target == "infer" and cur == "infer":
                return
            if target == "strata" and cur == target and cur_preset == strata_preset:
                return
            if target == "sglang" and cur == "sglang" and request:
                return
            if request and target == "sglang" and persisted_selection().get("ENGINE") == "sglang":
                raise ConnectionError("selected SGLang unavailable; no request-driven recovery")

            if _in_flight_target is not None:
                log.info(
                    "queued for %s (in-flight=%s, current=%s)",
                    flight,
                    _in_flight_target,
                    cur,
                )
                _in_flight_cond.wait(timeout=ENGINE_SWITCH_TIMEOUT_S + 5)
                continue

            _in_flight_target = flight
            try:
                run_switch_engine(target, strata_preset, request=request)
                eng2 = parse_engine_status()
                if target == "sglang" and eng2.get("engine") != "sglang":
                    raise ConnectionError("SGLang unavailable; request was not replayed")
                if target == "infer" and eng2.get("engine") != "infer":
                    raise RuntimeError(
                        f"after switch, engine={eng2.get('engine')!r} != 'infer'"
                    )
                if target in ("strata", "local") and (
                    eng2.get("engine") != target
                    or eng2.get("strata_preset") != strata_preset
                ):
                    raise RuntimeError(
                        f"after switch, engine={eng2!r} != {target}/{strata_preset!r}"
                    )
            finally:
                _in_flight_target = None
                _in_flight_cond.notify_all()
            return


def ensure_profile(profile: str, *, request: bool = False) -> None:
    """Serialize switches; coalesce waiters for the same in-flight target."""
    global _in_flight_target


    with _in_flight_cond:
        while True:
            cur = current_profile()
            engine = parse_engine_status().get("engine")
            local = engine == "local" or persisted_selection().get("ENGINE") == "local"
            if request and local:
                raise ConnectionError("A local preset is selected; switch presets explicitly")
            if cur == profile and engine == "infer" and not local:
                return

            if _in_flight_target is not None:
                # Wait for in-flight switch; if it was our target, re-check.
                target = _in_flight_target
                log.info(
                    "queued for profile=%s (in-flight=%s, current=%s)",
                    profile,
                    target,
                    cur,
                )
                _in_flight_cond.wait(timeout=SWITCH_TIMEOUT_S + 5)
                continue

            # Claim the switch slot. Waiters use wait() (releases lock) while
            # run_switch blocks here under the condition lock (~10–30s).
            _in_flight_target = profile
            try:
                if local or current_profile() != profile:
                    try:
                        run_switch(profile, request=request)
                    except RuntimeError:
                        if request and persisted_selection().get("ENGINE") == "local":
                            raise ConnectionError("A local preset is selected; switch presets explicitly") from None
                        raise
                if current_profile() != profile:
                    raise RuntimeError(
                        f"after switch, CONTEXT_PROFILE={current_profile()!r} "
                        f"!= requested {profile!r}"
                    )
            finally:
                _in_flight_target = None
                _in_flight_cond.notify_all()
            return


def run_switch_model(alias: str) -> None:
    """Run switch-model.sh; raises on failure / timeout."""
    _set_progress(expected_s=SWITCH_EXPECTED_S)
    _run_script_with_stages(
        [SWITCH_MODEL_SCRIPT, alias],
        label=f"model:{alias}",
        timeout_s=SWITCH_TIMEOUT_S,
        initial_stage="switching_model",
        initial_detail=f"loading GGUF alias={alias} (~10–40s)",
    )


def _spawn_ui_switch(label: str, expected_s: int, runner) -> dict:
    """Start a switch in a daemon thread; return status immediately (HTTP 202).

    Cursor /v1 completion paths still call ensure_* synchronously. UI buttons
    must not block the browser on a 30–120s POST — they poll GET /status.
    """
    global _ui_pending_target

    with _in_flight_cond:
        if _ui_pending_target is not None or _in_flight_target is not None:
            current = _in_flight_target or _ui_pending_target
            if current == label:
                payload = status_payload()
                payload["ok"] = True
                payload["accepted"] = True
                payload["async"] = True
                return payload
            raise RuntimeError(
                f"already switching → {current}; wait for it to finish or fail"
            )
        _ui_pending_target = label
        _set_progress(
            stage="starting",
            detail="queued",
            target=label,
            expected_s=expected_s,
            error="",
        )

    def work() -> None:
        global _ui_pending_target
        try:
            runner()
            _set_progress(stage="done", detail="ready", error="")
        except Exception as exc:  # noqa: BLE001
            log.exception("async switch %s failed", label)
            _set_progress(stage="failed", detail=str(exc), error=str(exc))
        finally:
            with _in_flight_cond:
                if _ui_pending_target == label:
                    _ui_pending_target = None
                _in_flight_cond.notify_all()
            # Keep final stage/error visible briefly for the next poll, then
            # clear so idle status stays clean. Failed errors linger longer.
            # Match on stage only — run_switch_* may rewrite progress.target.
            snap = _progress_snapshot()
            delay = 8.0 if snap.get("stage") == "failed" else 2.0
            time.sleep(delay)
            with _progress_lock:
                if _progress.get("stage") == "done":
                    _progress["stage"] = None
                    _progress["detail"] = ""
                    _progress["target"] = None
                    _progress["started_at"] = None
                    _progress["expected_s"] = None
                    _progress["error"] = None
                # leave stage=failed + error for the UI to display

    threading.Thread(
        target=work, name=f"switch-{label}", daemon=True
    ).start()
    payload = status_payload()
    payload["ok"] = True
    payload["accepted"] = True
    payload["async"] = True
    return payload


def ensure_model(alias: str) -> None:
    """Serialize model switches on the same lock as context profiles."""
    global _in_flight_target

    canon = canonicalize_alias(alias)
    if canon is None:
        raise ValueError(f"unknown model alias {alias!r}")


    with _in_flight_cond:
        while True:
            cur = current_model_alias()
            engine = parse_engine_status().get("engine")
            local = engine == "local" or persisted_selection().get("ENGINE") == "local"
            if cur == canon and engine == "infer" and not local:
                return

            if _in_flight_target is not None:
                target = _in_flight_target
                log.info(
                    "queued for model=%s (in-flight=%s, current=%s)",
                    canon,
                    target,
                    cur,
                )
                _in_flight_cond.wait(timeout=SWITCH_TIMEOUT_S + 5)
                continue

            _in_flight_target = canon
            try:
                if local or current_model_alias() != canon:
                    run_switch_model(canon)
                if current_model_alias() != canon:
                    raise RuntimeError(
                        f"after switch, model={current_model_alias()!r} "
                        f"!= requested {canon!r}"
                    )
            finally:
                _in_flight_target = None
                _in_flight_cond.notify_all()
            return


def ensure_preset(preset_id: str) -> None:
    """Apply a named UI preset (infer model+context, or Strata handoff)."""
    preset_id = LOCAL_MODEL_ALIASES.get(preset_id, preset_id)
    meta = PRESET_BY_ID.get(preset_id)
    if meta is None:
        known = ", ".join([*LOCAL_MODEL_ALIASES.keys(), *(p["id"] for p in UI_PRESETS)])
        raise ValueError(f"unknown preset {preset_id!r}; known: {known}")
    if meta["engine"] == "local":
        ensure_engine("local", preset_id)
        return
    if meta["engine"] == "sglang":
        ensure_engine("sglang")
        return

    if meta["engine"] == "strata":
        ensure_engine("strata", meta["strata_preset"])
        return

    ensure_engine("infer")
    ensure_model(meta["alias"])
    ensure_profile(meta["profile"])


def upstream_model_id() -> str:
    """Real llama-server --alias on :8080. Never send gpt-4o-mini* upstream."""
    env_alias = env_get("MODEL_ALIAS")
    if env_alias and not env_alias.startswith("gpt-4o-mini"):
        return env_alias
    try:
        with urllib.request.urlopen(f"{UPSTREAM}/v1/models", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        items = data.get("data") or []
        if items:
            mid = items[0].get("id") or ""
            if mid and not str(mid).startswith("gpt-4o-mini"):
                return str(mid)
    except (
        urllib.error.URLError,
        urllib.error.HTTPError,
        TimeoutError,
        json.JSONDecodeError,
        KeyError,
        IndexError,
    ):
        pass
    raise ConnectionError("Active infer model identity unavailable")


def persisted_selection() -> dict:
    try:
        with open(ENGINE_STATE_FILE, encoding="utf-8") as source:
            return dict(line.strip().split("=", 1) for line in source if "=" in line)
    except OSError:
        return {}


def sglang_config() -> dict:
    """Private measured selection: vision is retained, not qualified or disabled."""
    try:
        with open(SGLANG_CONFIG, encoding="utf-8") as source:
            config = json.load(source)
        if (config.get("engine") != "sglang" or config.get("model_name") != SGLANG_MODEL
                or config.get("logical_context") != 131072 or config.get("parallel") != 1
                or config.get("port") != 8080 or config.get("host") != "0.0.0.0"
                or not isinstance(config.get("api_key"), str) or not config["api_key"]):
            raise ValueError("invalid measured selection")
        return config
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise ConnectionError("SGLang selected configuration unavailable or invalid") from exc


def sglang_model_id(config: dict, connection) -> str:
    """Require SGLang's actual model identity and advertised logical context."""
    try:
        connection.request("GET", urlsplit(UPSTREAM).path.rstrip("/") + "/v1/models",
                           headers={"Authorization": "Bearer " + config["api_key"]})
        with connection.getresponse() as response:
            if response.status != 200:
                raise ValueError("metadata rejected")
            models = json.load(response)
        matches = [item for item in models.get("data", []) if item.get("id") == config["model_name"]]
        if len(matches) != 1 or matches[0].get("max_model_len") != 131072:
            raise ValueError("selected identity/context mismatch")
        return config["model_name"]
    except (OSError, ValueError, TypeError, AttributeError, http.client.HTTPException) as exc:
        raise ConnectionError("SGLang identity/context unavailable or mismatched") from exc


def running_generation(unit: str) -> tuple[str, str]:
    """Bind a request to an active invocation and its live main process."""
    try:
        result = subprocess.run(
            ["systemctl", "--user", "show", unit,
             "--property=ActiveState,SubState,InvocationID,MainPID"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        properties = dict(line.split("=", 1) for line in result.stdout.splitlines() if "=" in line)
        if (properties.get("ActiveState") != "active"
                or properties.get("SubState") != "running"
                or not properties.get("InvocationID")
                or not properties.get("MainPID", "").isdigit()
                or int(properties["MainPID"]) <= 0):
            raise ValueError("generation not ready")
        return properties["InvocationID"], properties["MainPID"]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ConnectionError(f"{unit} unavailable") from exc


class DownstreamDisconnected(ConnectionError):
    """The caller left; cancel upstream work without writing a response."""


def _iq3_evidence_leg(sock, *, accepted):
    """Read an established, connected Linux TCP socket; never serialize addresses."""
    if (not isinstance(sock, socket.socket) or sock.family != socket.AF_INET
            or sock.type != socket.SOCK_STREAM):
        return None
    local, sport = sock.getsockname()
    peer, dport = sock.getpeername()
    if (not local.startswith("127.") or not peer.startswith("127.")
            or (accepted and sport != _IQ3_EVIDENCE_PICKER_PORT)
            or (not accepted and dport != _IQ3_EVIDENCE_BACKEND_PORT)
            or sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 1) != b"\x01"):  # TCP_ESTABLISHED
        return None
    fd = sock.fileno()
    inode = os.fstat(fd).st_ino
    # Linux SO_COOKIE is a native-endian uint64, also exposed as ss's hex sk:.
    raw = sock.getsockopt(socket.SOL_SOCKET, getattr(socket, "SO_COOKIE", 57), 8)
    cookie = int.from_bytes(raw, sys.byteorder)
    if not inode or len(raw) != 8 or not cookie:
        return None
    return [sport, dport, fd, inode, cookie]


def _emit_iq3_evidence(upstream, downstream, generation):
    """Best effort only. The request owns both sockets and holds the cancellation lock."""
    try:
        if not isinstance(downstream, socket.socket) or downstream.family != socket.AF_INET:
            return
        sink = os.lstat(_IQ3_EVIDENCE_SOCKET)
        if (not stat.S_ISSOCK(sink.st_mode) or stat.S_IMODE(sink.st_mode) != 0o600
                or sink.st_uid != os.getuid()):
            return
        invocation = os.environ.get("INVOCATION_ID", "")
        if not (re.fullmatch("[0-9a-f]{32}", invocation)
                and isinstance(generation, str) and re.fullmatch("[0-9a-f]{32}", generation)):
            return
        up = _iq3_evidence_leg(upstream, accepted=False)
        down = _iq3_evidence_leg(downstream, accepted=True)
        if up is None or down is None:
            return
        at_ns = time.monotonic_ns()
        if (up != _iq3_evidence_leg(upstream, accepted=False)
                or down != _iq3_evidence_leg(downstream, accepted=True)):
            return
        record = dict(version=1, at_ns=at_ns, invocation=invocation, generation=generation,
                      up=up, down=down)
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as sender:
            sender.connect(_IQ3_EVIDENCE_SOCKET)
            # Pin delivery to the checked endpoint; do not follow a replaced path.
            current = os.lstat(_IQ3_EVIDENCE_SOCKET)
            if (os.path.samestat(sink, current) and current.st_mode == sink.st_mode
                    and current.st_uid == sink.st_uid):
                sender.send(json.dumps(record, separators=(",", ":")).encode("ascii"))
    except (OSError, ValueError):
        # Missing observer, backpressure, cancellation or unavailable kernel evidence:
        # never retry, log request details, or affect normal request handling.
        return


class RequestCancellation:
    """Cover connect, metadata, dispatch, header wait and response consumption."""

    def __init__(self, downstream, connections):
        self.downstream = downstream
        self.connections = connections
        self.sockets = []
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.stopped = threading.Event()
        self.watcher = None

    def _disconnected(self):
        if self.downstream is None:
            return False
        try:
            readable, _, _ = select.select([self.downstream], [], [], 0)
            return bool(readable) and not self.downstream.recv(1, socket.MSG_PEEK)
        except OSError:
            return True

    def _cancel(self):
        with self.lock:
            self.cancelled.set()
            sockets = self.sockets + [item.sock for item in self.connections if item.sock is not None]
            for upstream_socket in sockets:
                try:
                    upstream_socket.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
                upstream_socket.close()

    def start(self):
        self.check()
        if self.downstream is not None:
            def watch():
                while not self.stopped.wait(0.1):
                    if self._disconnected():
                        self._cancel()
                        return
            self.watcher = threading.Thread(target=watch, daemon=True)
            self.watcher.start()

    def connected(self, upstream_socket, *, iq3_generation=None):
        # A connect may publish its socket after the watcher has cancelled.
        with self.lock:
            self.sockets.append(upstream_socket)
            if iq3_generation is not None and not self.cancelled.is_set():
                _emit_iq3_evidence(upstream_socket, self.downstream, iq3_generation)
        self.check()

    def check(self):
        if self.cancelled.is_set() or self._disconnected():
            self._cancel()
            raise DownstreamDisconnected("downstream disconnected")

    def close(self):
        self.stopped.set()
        if self.watcher is not None:
            self.watcher.join()


def require_iq3_selection():
    status = parse_engine_status()
    if (status.get("engine") != "strata" or status.get("selected_engine") != "strata"
            or status.get("strata_preset") != IQ3_PRESET
            or status.get("selected_strata_preset") != IQ3_PRESET):
        raise ConnectionError("Select the Strata IQ3_XXS · 128K preset first")
    try:
        unit = subprocess.run(
            ["systemctl", "--user", "show", "strata-iq3.service", "-p", "ActiveState", "-p", "InvocationID"],
            capture_output=True, text=True, check=True, timeout=5,
        )
        props = dict(line.split("=", 1) for line in unit.stdout.splitlines())
        if props.get("ActiveState") != "active" or not props.get("InvocationID"):
            raise ValueError("missing live IQ3 invocation")
        return props["InvocationID"]
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise ConnectionError("Strata IQ3 unit is not ready") from exc


def local_generation(model_id):
    state = persisted_selection()
    accepted = state.get("LOCAL_INVOCATION", "")
    if (model_id not in LOCAL_MODELS or state.get("ENGINE") != "local"
            or state.get("STRATA_PRESET") != model_id or not re.fullmatch(r"[0-9a-f]{32}", accepted)):
        raise ConnectionError("Local preset not selected or not ready")
    live = running_generation("picker-local.service")
    if accepted != live[0]:
        raise ConnectionError("Local invocation is not the warmed selection")
    return live


def selected_model_response(data, path, headers, *, downstream=None, get_model=None):
    """Forward only to the explicitly selected, generation-checked model."""
    alias = data["model"] if get_model is None else get_model
    if alias == IQ3_ALIAS:
        model_id, upstream, generation = IQ3_MODEL, UPSTREAM, require_iq3_selection
    elif alias in LOCAL_MODELS:
        model_id, upstream = alias, LOCAL_UPSTREAM
        accepted = local_generation(model_id)  # Do not queue an unready request for a later switch.

        def generation():
            if local_generation(model_id) != accepted:
                raise ConnectionError("Local selection changed before dispatch")
            return accepted
    else:
        raise ConnectionError("Unknown selected model")

    bearer = next(value for key, value in headers.items() if key.lower() == "authorization")

    def verify_model(connection):
        connection.request("GET", urlsplit(upstream).path.rstrip("/") + "/v1/models",
                           headers={"Authorization": bearer})
        try:
            with connection.getresponse() as response:
                if response.status != 200:
                    raise ValueError("metadata rejected")
                models = json.load(response)["data"]
                if not isinstance(models, list) or len(models) != 1 or models[0]["id"] != model_id:
                    raise ValueError("unexpected model")
                if alias in LOCAL_MODELS:
                    row = models[0]
                    if alias.startswith("qwen36-exl3-"):
                        context = row["max_model_len"]
                    elif alias in LLAMACPP_MODELS:
                        if row["owned_by"] != "llamacpp":
                            raise ValueError("wrong llama.cpp runtime")
                        context = row["meta"]["n_ctx"]
                    else:  # Strata and Maya both advertise the running engine's context here.
                        if row["status"]["value"] != "loaded":
                            raise ValueError("local model not loaded")
                        context = row["meta"]["n_ctx"]
                    if context != LOCAL_MODELS[alias]["context"]:
                        raise ValueError("unexpected local context")
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ConnectionError("Selected model identity unavailable or mismatched") from exc
        return model_id

    return selected_response(data, path, headers, generation, verify_model,
                             downstream=downstream, local=alias in LOCAL_MODELS, iq3=alias == IQ3_ALIAS)


@contextmanager
def sglang_response(data: dict, path: str, headers: dict[str, str], *, downstream=None):
    """Pin dispatch to a ready generation; share the handoff lease until EOF."""
    config = sglang_config()
    authorization = [value for key, value in headers.items() if key.lower() == "authorization"]
    if (len(authorization) != 1 or not hmac.compare_digest(
            authorization[0].encode("utf-8"), ("Bearer " + config["api_key"]).encode("utf-8"))):
        raise PermissionError("valid LAN bearer required")
    try:
        ensure_engine("sglang", request=True)
    except RuntimeError as exc:
        raise ConnectionError("SGLang service unavailable; request was not replayed") from exc

    def verify_generation():
        if sglang_config() != config:
            raise ConnectionError("SGLang configuration changed after authentication")
        return running_generation(os.environ.get("SGLANG_UNIT", "sglang-quality.service"))

    with selected_response(data, path, headers, verify_generation,
                           lambda conn: sglang_model_id(config, conn), downstream=downstream) as response:
        yield response


@contextmanager
def shared_handoff_lease():
    # Do not hold _switch_lock here: handoffs acquire it before invoking the
    # shell's exclusive flock. Concurrent quality requests share this lease.
    with open(ENGINE_STATE_FILE + ".switch.lock", "a+b") as lease:
        deadline = time.monotonic() + ENGINE_SWITCH_TIMEOUT_S
        while True:
            try:
                fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise ConnectionError("Backend handoff lease unavailable")
                time.sleep(0.05)
        yield


def require_local_peer(sock, main_pid):
    """Authenticate the connected socket's server cgroup before sending the LAN bearer."""
    host, port = sock.getpeername()
    client, client_port = sock.getsockname()
    if host != "127.0.0.1" or client != host:
        raise ConnectionError("Local backend must use IPv4 loopback")
    groups = (Path("/proc") / main_pid / "cgroup").read_text().splitlines()
    group = next((s[3:] for s in groups if s.startswith("0::")), "")
    if not group.endswith("/picker-local.service"):
        raise ConnectionError("Local worker cgroup unavailable")
    # Match the server half of this connection (not just the listener UID);
    # ss also reports dual-stack sockets as IPv4-mapped loopback addresses.
    filt = f"sport = :{port} and dport = :{client_port}"
    try:
        result = subprocess.run(["/usr/bin/ss", "-HtenO", "state", "established", filt],
                                capture_output=True, text=True, check=True, timeout=3)
    except subprocess.SubprocessError as exc:
        raise ConnectionError("Cannot identify local backend socket") from exc
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) < 5:
            continue
        if (fields[2] not in (f"{host}:{port}", f"[::ffff:{host}]:{port}")
                or fields[3] not in (f"{client}:{client_port}", f"[::ffff:{client}]:{client_port}")):
            continue
        if any(f == "cgroup:" + group or f.startswith("cgroup:" + group + "/") for f in fields[4:]):
            return
    raise ConnectionError("Connected backend is not the selected unit")


@contextmanager
def selected_response(data, path, headers, verify_generation, verify_model, *, downstream, local=False, iq3=False):
    with shared_handoff_lease():
        generation = verify_generation()
        upstream = urlsplit(LOCAL_UPSTREAM if local else UPSTREAM)
        connection_type = http.client.HTTPSConnection if upstream.scheme == "https" else http.client.HTTPConnection
        connection = connection_type(upstream.hostname, upstream.port, timeout=5)
        metadata_connection = connection_type(upstream.hostname, upstream.port, timeout=5)
        # HTTP/1.0 metadata can close its socket. Never implicitly reconnect;
        # pin each credential-bearing request to a checked connected socket.
        connection.auto_open = False
        metadata_connection.auto_open = False
        cancellation = RequestCancellation(downstream, (connection, metadata_connection))
        try:
            cancellation.start()
            if not local:
                connection.connect()
                cancellation.connected(connection.sock, iq3_generation=generation if iq3 else None)
                bound_socket = connection.sock
            metadata_connection.connect()
            cancellation.connected(metadata_connection.sock, iq3_generation=generation if iq3 else None)
            if verify_generation() != generation:
                raise ConnectionError("Backend changed before metadata")
            if local:
                require_local_peer(metadata_connection.sock, generation[1])
            model_id = verify_model(metadata_connection)
            cancellation.check()
            if local:
                metadata_connection.close()
                connection.connect()
                cancellation.connected(connection.sock)
                require_local_peer(connection.sock, generation[1])
                bound_socket = connection.sock
            if verify_generation() != generation or connection.sock is not bound_socket:
                raise ConnectionError("Backend changed before dispatch")
            body = None
            if data is not None:
                data["model"] = model_id
                body = json.dumps(data, separators=(",", ":")).encode("utf-8")
            request_headers = {
                key: value for key, value in headers.items()
                if key.lower() not in HOP_BY_HOP and key.lower() not in ("content-length", "host")
            }
            if body is not None:
                request_headers["Content-Length"] = str(len(body))
            # Two cold 249K Glimmer prompts took 607s before both could answer.
            # Allow for queued prefill without relaxing metadata or client timeouts.
            bound_socket.settimeout(1200 if local and data is not None and model_id in GLIMMER_MODELS else 600)
            cancellation.check()
            connection.request(
                "GET" if data is None else "POST", upstream.path.rstrip("/") + path,
                body=body, headers=request_headers,
            )
            response = connection.getresponse()
            try:
                cancellation.check()
                yield response.status, [
                    (key, value) for key, value in response.getheaders() if key.lower() not in HOP_BY_HOP
                ], response
            finally:
                response.close()
        except (OSError, http.client.HTTPException) as exc:
            cancellation.check()
            raise ConnectionError("Backend unavailable; request was not replayed") from exc
        finally:
            cancellation.close()
            connection.close()
            metadata_connection.close()

def rewrite_model(body: bytes) -> bytes:
    data = json.loads(body.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError("JSON body must be an object")
    model = data.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError("missing string field 'model'")
    profile = MODEL_TO_PROFILE.get(model)
    if profile is None:
        known = ", ".join(sorted(MODEL_TO_PROFILE))
        raise ValueError(f"unknown model {model!r}; known: {known}")
    ensure_profile(profile, request=True)
    data["model"] = upstream_model_id()
    return json.dumps(data, separators=(",", ":")).encode("utf-8")


def models_payload() -> bytes:
    created = int(time.time())
    data = []
    seen = set()

    def add(row: dict) -> None:
        mid = row["id"]
        if mid not in seen:
            seen.add(mid)
            data.append(row)

    # Alias and canonical entries must reflect the same availability snapshot.
    available = {mid: meta for mid, meta in LOCAL_MODELS.items() if local_available(mid)}
    for alias, canonical in LOCAL_MODEL_ALIASES.items():
        meta = available.get(canonical)
        if meta:
            add({
                "id": alias,
                "object": "model",
                "created": created,
                "owned_by": "local",
                "max_model_len": meta["context"],
                "canonical_id": canonical,
                "parallel": int(meta.get("parallel", 1)),
            })

    # Canonical local model IDs.
    for model_id, meta in available.items():
        row = {
            "id": model_id,
            "object": "model",
            "created": created,
            "owned_by": "local",
            "max_model_len": meta["context"],
            "parallel": int(meta.get("parallel", 1)),
        }
        if model_id in CANONICAL_TO_ALIAS:
            row["alias"] = CANONICAL_TO_ALIAS[model_id]
        add(row)

    # Strata, SGLang, and legacy infer router entries.
    add({
        "id": IQ3_ALIAS,
        "object": "model",
        "created": created,
        "owned_by": "strata",
        "max_model_len": 131072,
    })
    if os.path.isfile(SGLANG_CONFIG):
        add({
            "id": "sglang-quality",
            "object": "model",
            "created": created,
            "owned_by": "sglang",
            "max_model_len": 131072,
            "text_qualified": True,
            "tools_qualified": True,
            "vision_qualified": False,
        })
    for mid, profile in MODEL_TO_PROFILE.items():
        add({
            "id": mid,
            "object": "model",
            "created": created,
            "owned_by": "infer-context-router",
            "profile": profile,
        })
    return json.dumps({"object": "list", "data": data}).encode("utf-8")


def proxy_request(
    method: str,
    path: str,
    headers: dict[str, str],
    body: Optional[bytes],
) -> tuple[int, list[tuple[str, str]], bytes | object]:
    """Return status, headers, and either bytes or a streaming file-like."""
    url = f"{UPSTREAM}{path}"
    req_headers = {
        k: v
        for k, v in headers.items()
        if k.lower() not in HOP_BY_HOP and k.lower() != "content-length"
    }
    if body is not None:
        req_headers["Content-Length"] = str(len(body))
    req = urllib.request.Request(url, data=body, headers=req_headers, method=method)
    try:
        resp = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as err:
        resp = err
    except urllib.error.URLError as err:
        raise ConnectionError(f"upstream unreachable: {err}") from err

    out_headers: list[tuple[str, str]] = []
    for k, v in resp.headers.items():
        if k.lower() in HOP_BY_HOP:
            continue
        out_headers.append((k, v))
    # Stream body for chat/completions (SSE) and large payloads.
    return resp.status if hasattr(resp, "status") else resp.code, out_headers, resp


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle_one_request(self) -> None:
        self._response_started = False
        super().handle_one_request()

    def send_response(self, code: int, message=None) -> None:
        self._response_started = True
        super().send_response(code, message)

    def _authenticate(self) -> bool:
        """Reject duplicate/missing/wrong bearer before switches or metadata."""
        key = None
        # Preserve authenticated Q2/infer recovery when the new config is absent
        # or malformed. Promotion keeps the existing LAN credential unchanged.
        for path in (SGLANG_CONFIG, FALLBACK_CONFIG):
            try:
                with open(path, encoding="utf-8") as source:
                    candidate = json.load(source).get("api_key")
                if isinstance(candidate, str) and candidate:
                    key = candidate
                    break
            except (OSError, ValueError, AttributeError):
                continue
        if key is None:
            self.close_connection = True
            self._send_json(503, {"error": {"message": "LAN credential unavailable", "type": "upstream_unavailable"}})
            return False
        values = self.headers.get_all("Authorization", [])
        valid = len(values) == 1 and hmac.compare_digest(
            values[0].encode("utf-8"), ("Bearer " + key).encode("utf-8"))
        if not valid:
            self.close_connection = True
            self._send_json(401, {"error": {"message": "valid LAN bearer required", "type": "authentication_error"}})
            return False
        return True

    def log_message(self, fmt: str, *args) -> None:
        log.info("%s - " + fmt, self.address_string(), *args)

    def _cors_headers(self) -> None:
        # Needed so the llama-server Web UI on :8080 can call /status and /switch.
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers", "Authorization, Content-Type"
        )
        self.send_header("Access-Control-Max-Age", "86400")
        # Opt into cross-origin reads if a page sets COEP require-corp.
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")

    def _send_json(self, code: int, payload: dict) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, code: int, html: str) -> None:
        raw = html.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(raw)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return b""
        return self.rfile.read(length)

    def _proxy(self, method: str, body: Optional[bytes] = None) -> None:
        path, headers_in = self.path, dict(self.headers.items())
        try:
            # A legacy alias can finish its profile switch just before an explicit
            # local handoff. Resolve the actual owner again at dispatch, under lease.
            with shared_handoff_lease():
                state = persisted_selection()
                if state.get("ENGINE") != "local":
                    status, headers, resp = proxy_request(method, path, headers_in, body)
                elif method != "GET":
                    self._send_json(503, {"error": {"message": "Use the selected local chat model or explicitly switch presets", "type": "upstream_unavailable"}})
                    return
            if state.get("ENGINE") == "local":
                try:
                    with selected_model_response(None, path, headers_in, get_model=state.get("STRATA_PRESET", ""),
                                                 downstream=self.connection) as response:
                        self._relay_response(*response, downstream_timeout=30, monitor_disconnect=False)
                except DownstreamDisconnected:
                    self.close_connection = True
                except (OSError, http.client.HTTPException):
                    if not self._response_started:
                        self._send_json(503, {"error": {"message": "Local backend unavailable", "type": "upstream_unavailable"}})
                return
        except ConnectionError as exc:
            self._send_json(502, {"error": {"message": str(exc), "type": "upstream_error"}})
            return

        self._relay_response(status, headers, resp, downstream_timeout=30)

    def _relay_response(
        self, status: int, headers: list, resp, *, downstream_timeout: Optional[float] = None, monitor_disconnect: bool = True
    ) -> None:
        previous_timeout = self.connection.gettimeout()
        self.close_connection = True
        stopped = threading.Event()
        watcher = None
        if downstream_timeout is not None and monitor_disconnect:
            upstream_socket = getattr(getattr(getattr(resp, "fp", None), "raw", None), "_sock", None)
            if upstream_socket is not None:
                def watch_disconnect():
                    while not stopped.wait(0.2):
                        try:
                            readable, _, _ = select.select([self.connection], [], [], 0)
                            if readable and not self.connection.recv(1, socket.MSG_PEEK):
                                upstream_socket.shutdown(socket.SHUT_RDWR)
                                return
                        except OSError:
                            try:
                                upstream_socket.shutdown(socket.SHUT_RDWR)
                            except OSError:
                                pass
                            return
                watcher = threading.Thread(target=watch_disconnect, daemon=True)
                watcher.start()
        try:
            if downstream_timeout is not None:
                # Applies only to this accepted client socket, not the separate
                # upstream socket's long prefill/read allowance.
                self.connection.settimeout(downstream_timeout)
            self.send_response(status)
            for key, value in headers:
                self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = resp.read1(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException):
            # Once headers/streaming begin, close the failed stream. Never append
            # a second response, reconnect, or replay against another generation.
            self.close_connection = True
            log.warning("upstream/client stream closed before completion")
        finally:
            stopped.set()
            if watcher is not None:
                watcher.join(timeout=1)
            try:
                resp.close()
            finally:
                if downstream_timeout is not None:
                    try:
                        self.connection.settimeout(previous_timeout)
                    except OSError:
                        pass

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path in ("/", "/ui", "/ui/"):
            self._send_html(200, served_ui_html())
            return
        if not self._authenticate():
            return
        if path in ("/status", "/status/"):
            self._send_json(200, status_payload())
            return
        if path in ("/v1/models", "/v1/models/"):
            raw = models_payload()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self._cors_headers()
            self.end_headers()
            self.wfile.write(raw)
            return
        if path in ("/health", "/health/") or path.startswith("/v1/") or path == "/props":
            self._proxy("GET")
            return
        self._send_json(
            404,
            {
                "error": {
                    "message": (
                        f"no route for {path}; use / (UI), /status, /switch, "
                        "/switch-model, /switch-preset, /switch-engine, "
                        "/v1/* (proxy), or /health"
                    ),
                    "type": "not_found",
                }
            },
        )

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if not self._authenticate():
            return
        body = self._read_body()
        try:
            data = json.loads(body.decode("utf-8")) if body else {}
        except (ValueError, UnicodeError):
            self._send_json(400, {"error": {"message": "invalid JSON", "type": "invalid_request"}})
            return
        raw_alias = data.get("model") if isinstance(data, dict) else None
        alias = LOCAL_MODEL_ALIASES.get(raw_alias, raw_alias) if isinstance(raw_alias, str) else None
        if isinstance(alias, str) and (alias in ("sglang-quality", IQ3_ALIAS) or alias in LOCAL_MODELS):
            if path != "/v1/chat/completions" or urlsplit(self.path).query:
                self._send_json(400, {"error": {"message": f"{raw_alias} supports only /v1/chat/completions", "type": "invalid_request"}})
                return
            if alias != raw_alias:
                data = dict(data, model=alias)
            try:
                transport = sglang_response if alias == "sglang-quality" else selected_model_response
                with transport(data, path, dict(self.headers.items()), downstream=self.connection) as response:
                    self._relay_response(*response, downstream_timeout=30, monitor_disconnect=False)
            except DownstreamDisconnected:
                self.close_connection = True
            except (ConnectionError, OSError, http.client.HTTPException, RuntimeError):
                if not self._response_started:
                    if alias == "sglang-quality":
                        message = "SGLang unavailable; request was not replayed"
                    else:
                        message = f"Select the {PRESET_BY_ID[alias]['label']} preset and check its availability; request was not replayed"
                    self._send_json(503, {"error": {"message": message, "type": "upstream_unavailable"}})
                else:
                    self.close_connection = True
            return
        if path in ("/switch", "/switch/"):
            try:
                data = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
                profile = data.get("profile")
                if not isinstance(profile, str) or profile not in PROFILES:
                    known = ", ".join(PROFILES)
                    raise ValueError(f"profile must be one of: {known}")
                sync = bool(data.get("sync"))
                if sync:
                    ensure_profile(profile)
                    payload = status_payload()
                    payload["ok"] = True
                    self._send_json(200, payload)
                else:
                    payload = _spawn_ui_switch(
                        profile,
                        SWITCH_EXPECTED_S,
                        lambda: ensure_profile(profile),
                    )
                    self._send_json(202, payload)
            except ValueError as exc:
                self._send_json(
                    400,
                    {"error": {"message": str(exc), "type": "invalid_request"}},
                )
            except RuntimeError as exc:
                self._send_json(
                    409 if "already switching" in str(exc) else 504,
                    {
                        "error": {
                            "message": str(exc),
                            "type": (
                                "switch_busy"
                                if "already switching" in str(exc)
                                else "switch_timeout"
                            ),
                        }
                    },
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("UI switch failed")
                self._send_json(
                    500,
                    {"error": {"message": str(exc), "type": "router_error"}},
                )
            return

        if path in ("/switch-model", "/switch-model/"):
            try:
                data = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
                alias = data.get("alias")
                if not isinstance(alias, str) or canonicalize_alias(alias) is None:
                    known = ", ".join(UI_MODELS)
                    raise ValueError(
                        f"alias must be a switch-model.sh name (UI: {known})"
                    )
                sync = bool(data.get("sync"))
                if sync:
                    ensure_model(alias)
                    payload = status_payload()
                    payload["ok"] = True
                    self._send_json(200, payload)
                else:
                    payload = _spawn_ui_switch(
                        alias,
                        SWITCH_EXPECTED_S,
                        lambda: ensure_model(alias),
                    )
                    self._send_json(202, payload)
            except ValueError as exc:
                self._send_json(
                    400,
                    {"error": {"message": str(exc), "type": "invalid_request"}},
                )
            except RuntimeError as exc:
                self._send_json(
                    409 if "already switching" in str(exc) else 504,
                    {
                        "error": {
                            "message": str(exc),
                            "type": (
                                "switch_busy"
                                if "already switching" in str(exc)
                                else "switch_timeout"
                            ),
                        }
                    },
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("UI model switch failed")
                self._send_json(
                    500,
                    {"error": {"message": str(exc), "type": "router_error"}},
                )
            return

        if path in ("/switch-preset", "/switch-preset/"):
            try:
                data = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
                raw_preset = data.get("preset")
                preset = (
                    LOCAL_MODEL_ALIASES.get(raw_preset, raw_preset)
                    if isinstance(raw_preset, str)
                    else raw_preset
                )
                if not isinstance(preset, str) or preset not in PRESET_BY_ID:
                    known = ", ".join([*LOCAL_MODEL_ALIASES.keys(), *(p["id"] for p in UI_PRESETS)])
                    raise ValueError(f"preset must be one of: {known}")
                meta = PRESET_BY_ID[preset]
                if meta["engine"] == "local" and not local_available(preset):
                    self._send_json(503, {"error": {"message": "Local weights unavailable", "type": "upstream_unavailable"}})
                    return
                expected = (
                    ENGINE_SWITCH_EXPECTED_S
                    if meta.get("engine") in ("strata", "sglang", "local")
                    else SWITCH_EXPECTED_S
                )
                sync = bool(data.get("sync"))
                if sync:
                    ensure_preset(preset)
                    payload = status_payload()
                    payload["ok"] = True
                    self._send_json(200, payload)
                else:
                    payload = _spawn_ui_switch(
                        preset,
                        expected,
                        lambda: ensure_preset(preset),
                    )
                    self._send_json(202, payload)
            except ValueError as exc:
                self._send_json(
                    400,
                    {"error": {"message": str(exc), "type": "invalid_request"}},
                )
            except RuntimeError as exc:
                self._send_json(
                    409 if "already switching" in str(exc) else 504,
                    {
                        "error": {
                            "message": str(exc),
                            "type": (
                                "switch_busy"
                                if "already switching" in str(exc)
                                else "switch_timeout"
                            ),
                        }
                    },
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("UI preset switch failed")
                self._send_json(
                    500,
                    {"error": {"message": str(exc), "type": "router_error"}},
                )
            return

        if path in ("/switch-engine", "/switch-engine/"):
            try:
                data = json.loads(body.decode("utf-8") or "{}")
                if not isinstance(data, dict):
                    raise ValueError("JSON body must be an object")
                engine = data.get("engine")
                if engine not in ("infer", "strata", "sglang", "local"):
                    raise ValueError("engine must be infer, strata, sglang or local")
                strata_preset = data.get("preset") or data.get("strata_preset") or ""
                if engine in ("strata", "local") and not isinstance(strata_preset, str):
                    raise ValueError("preset must be a string")
                if engine == "local":
                    strata_preset = LOCAL_MODEL_ALIASES.get(strata_preset, strata_preset)
                    if strata_preset not in LOCAL_MODELS:
                        raise ValueError("unknown local preset")
                    if not local_available(strata_preset):
                        self._send_json(503, {"error": {"message": "Local weights unavailable", "type": "upstream_unavailable"}})
                        return
                if engine == "strata" and not strata_preset:
                    strata_preset = IQ3_PRESET
                if engine not in ("strata", "local"):
                    strata_preset = ""
                label = f"{engine}:{strata_preset}" if strata_preset else engine
                sync = bool(data.get("sync"))
                if sync:
                    ensure_engine(engine, strata_preset)
                    payload = status_payload()
                    payload["ok"] = True
                    self._send_json(200, payload)
                else:
                    payload = _spawn_ui_switch(
                        label,
                        ENGINE_SWITCH_EXPECTED_S,
                        lambda: ensure_engine(engine, strata_preset),
                    )
                    self._send_json(202, payload)
            except ValueError as exc:
                self._send_json(
                    400,
                    {"error": {"message": str(exc), "type": "invalid_request"}},
                )
            except RuntimeError as exc:
                self._send_json(
                    409 if "already switching" in str(exc) else 504,
                    {
                        "error": {
                            "message": str(exc),
                            "type": (
                                "switch_busy"
                                if "already switching" in str(exc)
                                else "switch_timeout"
                            ),
                        }
                    },
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("UI engine switch failed")
                self._send_json(
                    500,
                    {"error": {"message": str(exc), "type": "router_error"}},
                )
            return

        if path in ("/v1/chat/completions", "/v1/completions"):
            try:
                body = rewrite_model(body)
            except ValueError as exc:
                msg = str(exc)
                err_type = (
                    "invalid_model" if msg.startswith("unknown model") else "invalid_request"
                )
                self._send_json(
                    400,
                    {"error": {"message": msg, "type": err_type}},
                )
                return
            except ConnectionError as exc:
                self._send_json(503, {"error": {"message": str(exc), "type": "upstream_unavailable"}})
                return
            except RuntimeError as exc:
                self._send_json(
                    504,
                    {"error": {"message": str(exc), "type": "switch_timeout"}},
                )
                return
            except Exception as exc:  # noqa: BLE001
                log.exception("switch/rewrite failed")
                self._send_json(
                    500,
                    {"error": {"message": str(exc), "type": "router_error"}},
                )
                return
            self._proxy("POST", body)
            return

        if path.startswith("/v1/"):
            self._proxy("POST", body if body else None)
            return

        self._send_json(
            404,
            {"error": {"message": f"no route for {path}", "type": "not_found"}},
        )

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self._cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    if not os.path.isfile(SWITCH_SCRIPT):
        log.error("missing switch script: %s", SWITCH_SCRIPT)
        return 1
    if not os.path.isfile(SWITCH_MODEL_SCRIPT):
        log.error("missing switch-model script: %s", SWITCH_MODEL_SCRIPT)
        return 1
    if not os.path.isfile(SWITCH_ENGINE_SCRIPT):
        log.error("missing switch-engine script: %s", SWITCH_ENGINE_SCRIPT)
        return 1

    try:
        hosts = resolve_listen_hosts(LISTEN_HOST)
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1

    servers = []
    for host in hosts:
        srv = ThreadingHTTPServer((host, LISTEN_PORT), Handler)
        servers.append(srv)
        log.info(
            "context-router listening on http://%s:%s → %s (profiles=%s)",
            host,
            LISTEN_PORT,
            UPSTREAM,
            ",".join(f"{m}→{p}" for m, p in MODEL_TO_PROFILE.items()),
        )

    # Serve additional binds on daemon threads; block on the first.
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()

    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        log.info("shutting down")
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
