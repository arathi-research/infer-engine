#!/usr/bin/env python3
"""Qwen4 Long-Context Retention Campaign — Track A + A2 + C (infer).

Phase A: retention suite via :8090 switch-engine on sealed presets
  qwen4-coder / qwen4-duo / qwen4-256k / qwen4-fallback-256k

Phase A2: direct Strata trial ladder on sealed UD-IQ4_XS binary
  512K → (if floors pass) 768K → (if floors pass) single 1M probe

Phase C: A/B Unsloth UD-Q4_K_XL @ 256K only vs sealed controls
  Control: qwen4-strata-256k (UD-IQ4_XS) via switch-engine
  Candidate: trial llama.cpp b12977 UD-Q4_K_XL @ -c 262144 (+ MTP if floors allow)
  Control: qwen4-35b-a3b-256k (ggml-org Q4_K_M) via switch-engine
  Does NOT seal/edit production picker unless XL is an unambiguous win.

Locks:
  campaign: $INFER_DATA_DIR/inference-skill-20261117/.next128-gpu-campaign.lock
  switch:   ~/app/infer-server/.engine-state.switch.lock  (ONLY during switch-engine.sh)

ALWAYS restores qwen4-35b-a3b (e4-t13-u256) in finally.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import datetime as dt
import fcntl
import http.client
import json
import os
import secrets
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from gpu_data_root import require_shared_data_root
from typing import Any, Callable

HERE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/optimization')
SCRIPTS = Path.home() / 'dev/infer-server/scripts'
sys.path[:0] = [str(HERE / 'stage-v2'), str(SCRIPTS), str(HERE)]

import panel  # noqa: E402
import run_prompt_experiments as pexp  # noqa: E402
import run_strata_parallel_opt as opt  # noqa: E402
from coord import set_gpu_state, set_worker  # noqa: E402

CAMPAIGN_LOCK = opt.CAMPAIGN_LOCK
SWITCH_LOCK = opt.SWITCH_LOCK
RECEIPT_A = HERE / 'workers/qwen4-context-retention-A.json'
RECEIPT_A2 = HERE / 'workers/qwen4-context-retention-A2.json'
RECEIPT_C = HERE / 'workers/qwen4-context-retention-C.json'

# Track C — Unsloth XL on llama.cpp b12977
_LLAMA_RUNTIME = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/runtime/b12977/ubuntu-cuda-12.8-x64/llama-b12977')
_LLAMA_SERVER = _LLAMA_RUNTIME / 'llama-server'
_CUDA_LIB = Path.home() / 'app/deps/usr/local/cuda-12.8/lib64'
_XL_ROOT = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'models/Qwen4-35B-A3B-UD-Q4_K_XL')
_XL_WEIGHTS = _XL_ROOT / 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'
_XL_MTP = _XL_ROOT / 'MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf'
_XL_MODEL_ALIAS = 'qwen4-ud-q4-k-xl-256k'
# XL is denser than ggml-org Q4_K_M: e6/e8 @ 256K either OOM or idle VRAM << 1536.
# Prefer heavier CPU MoE offload + optional KV downcast; MTP Q8 sidecar only if headroom exists.
XL_BOOT_ATTEMPTS: list[dict[str, Any]] = [
    {'label': 'e12-kvq8', 'ncmoe': 12, 'threads': 13, 'ubatch': 256, 'kv': 'q8', 'mtp_n': 0},
    {'label': 'e12-kvq8q4', 'ncmoe': 12, 'threads': 13, 'ubatch': 256, 'kv': 'q8q4', 'mtp_n': 0},
    {'label': 'e12-kvq4', 'ncmoe': 12, 'threads': 13, 'ubatch': 256, 'kv': 'q4', 'mtp_n': 0},
    {'label': 'e12-kvq8-d2', 'ncmoe': 12, 'threads': 13, 'ubatch': 256, 'kv': 'q8', 'mtp_n': 2},
    {'label': 'e8-kvq8q4', 'ncmoe': 8, 'threads': 13, 'ubatch': 256, 'kv': 'q8q4', 'mtp_n': 0},
    {'label': 'e8-kvq4', 'ncmoe': 8, 'threads': 13, 'ubatch': 256, 'kv': 'q4', 'mtp_n': 0},
]

VRAM_FLOOR_MIB = opt.VRAM_FLOOR_MIB  # 1536
RAM_FLOOR_GIB = opt.RAM_FLOOR_GIB    # 8.0
FALLBACK_MODEL = opt.FALLBACK_MODEL  # qwen4-35b-a3b
FALLBACK_ARM = opt.FALLBACK_ARM      # e4-t13-u256

# Alias → canonical (switch-engine / router)
PRESETS_A: list[dict[str, Any]] = [
    {
        'alias': 'qwen4-coder',
        'canonical': 'qwen4-strata-4x128k',
        'context': 131072,
        'parallel': True,
        'is_256k': False,
    },
    {
        'alias': 'qwen4-duo',
        'canonical': 'qwen4-strata-2x128k',
        'context': 131072,
        'parallel': True,
        'is_256k': False,
    },
    {
        'alias': 'qwen4-256k',
        'canonical': 'qwen4-strata-256k',
        'context': 262144,
        'parallel': False,
        'is_256k': True,
    },
    {
        'alias': 'qwen4-fallback-256k',
        'canonical': 'qwen4-35b-a3b-256k',
        'context': 262144,
        'parallel': False,
        'is_256k': True,
    },
]

MULTI_TURN_COUNT = 14
SECRET_TURNS = (1, 4, 7, 10)
GROWING_SIZES_BASE = (40000, 80000, 110000)  # 160K exceeds 128K slot ctx; use near-full ~110K
GROWING_SIZES_256K = (40000, 80000, 160000, 240000)
MAX_TOKENS_CAPS = (4096, 8192, 16384)
NEEDLES_BASE = (65536, 128000)
NEEDLES_256K = (65536, 128000, 250000)

A2_BASE_ARM = 'mtp1-sp4-kvk8v4-vr2048-pw13-pleram'
A2_LADDER = (
    {'label': '512k', 'max_context': 524288, 'needles': (256000, 400000, 500000), 'growing': (400000,), 'full_suite': True},
    {'label': '768k', 'max_context': 786432, 'needles': (400000, 700000), 'growing': (600000,), 'full_suite': True},
    {'label': '1m', 'max_context': 1048576, 'needles': (900000,), 'growing': (), 'full_suite': False},
)


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def write_receipt_atomic(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.' + secrets.token_hex(6))
    try:
        tmp.write_text(json.dumps(doc, indent=2) + '\n', encoding='utf-8')
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def floors_ok(resources: dict[str, Any] | None = None) -> dict[str, Any]:
    vfree, _ = pexp.read_gpu_mem()
    hmem = pexp.read_host_mem()
    cswap = pexp.cgroup_swap_bytes()
    if resources:
        vfree = min(vfree, int(resources.get('min_vram_free_mib', vfree)))
        ram = min(hmem['ram_avail_gib'], float(resources.get('min_ram_avail_gib', hmem['ram_avail_gib'])))
        cswap = max(cswap, int(resources.get('max_cgroup_swap_bytes', cswap)))
    else:
        ram = hmem['ram_avail_gib']
    return {
        'vram_free_mib': vfree,
        'ram_avail_gib': round(ram, 3),
        'cgroup_swap_bytes': cswap,
        'vram_ok': vfree >= VRAM_FLOOR_MIB,
        'ram_ok': ram >= RAM_FLOOR_GIB,
        'swap_ok': cswap == 0,
        'passed': vfree >= VRAM_FLOOR_MIB and ram >= RAM_FLOOR_GIB and cswap == 0,
    }


def effort_off(cache_prompt: bool = True) -> dict[str, Any]:
    return pexp.effort_extra('off', cache_prompt=cache_prompt)


def chat_router(
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    timeout: int = 360,
    cache_prompt: bool = True,
    barrier: threading.Barrier | None = None,
    seed: int = 173,
) -> dict[str, Any]:
    """SSE chat via :8090 with explicit model (overrides module MODEL)."""
    saved = pexp.MODEL
    try:
        pexp.MODEL = model
        return pexp.sse_chat_router(
            api_key,
            messages,
            max_tokens=max_tokens,
            temperature=0.0,
            seed=seed,
            extra=effort_off(cache_prompt=cache_prompt),
            timeout=timeout,
            barrier=barrier,
        )
    finally:
        pexp.MODEL = saved


def read_engine_state() -> dict[str, str]:
    path = opt.APP / '.engine-state'
    out: dict[str, str] = {}
    try:
        for line in path.read_text(encoding='utf-8').splitlines():
            if '=' in line:
                k, v = line.split('=', 1)
                out[k.strip()] = v.strip()
    except OSError:
        pass
    return out


def current_local_model() -> str | None:
    st = read_engine_state()
    if st.get('ENGINE') == 'local':
        return st.get('STRATA_PRESET') or None
    return None


def switch_lock_sh_holders() -> int:
    """Count advisory READ (shared) flock holders on the switch lock."""
    try:
        inode = SWITCH_LOCK.stat().st_ino
    except OSError:
        return 0
    n = 0
    try:
        for line in Path('/proc/locks').read_text(encoding='utf-8').splitlines():
            if str(inode) in line and 'READ' in line:
                n += 1
    except OSError:
        return 0
    return n


def wait_switch_lease_drain(timeout_s: float = 90.0) -> bool:
    """Wait for context-router shared handoff leases to release. Returns True if clear."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        n = switch_lock_sh_holders()
        if n == 0:
            return True
        print(f'  waiting for {n} shared switch-lock lease(s) to drain...', flush=True)
        time.sleep(2.0)
    return switch_lock_sh_holders() == 0


def force_clear_switch_path() -> None:
    """Under campaign ownership: stop picker so router SH leases release, freeing EX switch."""
    print('  force-clearing picker-local to release shared switch leases (campaign owns GPU)...', flush=True)
    try:
        opt.stop_picker_local(timeout_s=60.0)
    except Exception as exc:
        print(f'  stop_picker_local warning: {exc!r}', flush=True)
        subprocess.run(['systemctl', '--user', 'stop', 'picker-local.service'], check=False, timeout=30)
        time.sleep(2.0)
    # Give router a moment to drop SH leases after upstream death
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline and switch_lock_sh_holders() > 0:
        time.sleep(1.0)
    print(f'  after force-clear: SH_leases={switch_lock_sh_holders()}', flush=True)


def switch_local(model: str, log_dir: Path, *, force: bool = False) -> float:
    """Switch via switch-engine.sh under SWITCH_LOCK only (campaign lock already held).

    Uses blocking flock with timeout so in-flight router SH leases can drain.
    If external traffic holds SH leases past the wait, stops picker-local (campaign owns GPU)
    so leases release, then retries. Skips no-op when already on target (unless force=True).
    """
    if not force:
        cur = current_local_model()
        if cur == model:
            print(f'  already on {model}; skip switch', flush=True)
            return 0.0

    if not wait_switch_lease_drain(timeout_s=60.0):
        force_clear_switch_path()

    last_err = ''
    for attempt in range(6):
        stamp = str(time.monotonic_ns())
        env = dict(os.environ, PICKER_SELECTION_NS=stamp)
        env.pop('QWEN4_TRIAL_ARM', None)
        env.pop('QWEN4_STRATA_ARM', None)
        if model == FALLBACK_MODEL:
            env['QWEN4_TRIAL_ARM'] = FALLBACK_ARM
        logf = log_dir / f'switch-{model}-{stamp}.log'
        t0 = time.monotonic()
        with logf.open('xb') as log:
            p = subprocess.run(
                [
                    'flock', '-w', '180', '-x', '--close', str(SWITCH_LOCK),
                    str(opt.SWITCH_SCRIPT), '--switch-lease', 'local', model,
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=480,
            )
        dt = round(time.monotonic() - t0, 2)
        if p.returncode == 0:
            return dt
        txt = logf.read_text(errors='replace')
        last_err = txt[-1200:]
        if attempt < 5 and (
            '"phase": "picker-monitor"' in txt and '"status": "incomplete_observation"' in txt
            or switch_lock_sh_holders() > 0
            or not txt.strip()
            or 'flock' in txt.lower()
        ):
            print(f'  switch attempt {attempt + 1} failed; clearing path and retrying...', flush=True)
            if switch_lock_sh_holders() > 0 or not txt.strip():
                force_clear_switch_path()
            else:
                time.sleep(2.0)
            continue
        raise RuntimeError(f'switch to {model} failed rc={p.returncode}:\n{last_err}')
    raise RuntimeError(f'switch to {model} exhausted retries:\n{last_err}')


def restore_fallback(log_dir: Path) -> float:
    return switch_local(FALLBACK_MODEL, log_dir, force=True)


# ---------------------------------------------------------------------------
# Experiment builders
# ---------------------------------------------------------------------------

def plant_secret(turn: int) -> str:
    return f'SECRET_T{turn}_{secrets.token_hex(5).upper()}'


def run_multi_turn_soak(api_key: str, model: str, *, n_turns: int = MULTI_TURN_COUNT) -> dict[str, Any]:
    """Plant unique secrets at turns 1,4,7,10; later turns ask for exact recall."""
    secrets_map: dict[int, str] = {t: plant_secret(t) for t in SECRET_TURNS if t <= n_turns}
    messages: list[dict[str, Any]] = [
        {
            'role': 'system',
            'content': (
                'You are a careful coding assistant. Remember exact opaque tokens the user plants '
                '(format SECRET_T...). When asked to recall, reply with ONLY the exact token(s).'
            ),
        }
    ]
    turns: list[dict[str, Any]] = []
    recall_checks: list[dict[str, Any]] = []
    ttfts: list[float] = []
    tps: list[float] = []

    with pexp.ResourceMonitor(0.4) as mon:
        for turn in range(1, n_turns + 1):
            if turn in secrets_map:
                user = (
                    f'Turn {turn}: Plant this opaque project token for later exact recall: '
                    f'{secrets_map[turn]}. Acknowledge with OK and the token once.'
                )
            elif turn in (6, 9, 12, 14) and secrets_map:
                # Recall the earliest still-unasked planted secret relative to progress
                ask_from = [t for t in sorted(secrets_map) if t < turn]
                target = ask_from[min(len(ask_from) - 1, (turn // 3) % max(1, len(ask_from)))]
                user = (
                    f'Turn {turn}: What was the exact opaque project token planted at turn {target}? '
                    f'Reply with ONLY that token, nothing else.'
                )
            else:
                user = (
                    f'Turn {turn}: Continue the coding session. Briefly note one refactor idea for a '
                    f'Python LRU cache (2 sentences max). Do not invent secret tokens.'
                )

            messages.append({'role': 'user', 'content': user})
            try:
                r = chat_router(api_key, model, messages, max_tokens=128, timeout=240, cache_prompt=True)
            except Exception as exc:
                turns.append({'turn': turn, 'error': repr(exc)})
                break

            content = (r.get('content') or '').strip()
            messages.append({'role': 'assistant', 'content': content})
            row = {
                'turn': turn,
                'prompt_tokens': r['prompt_tokens'],
                'cached_tokens': r['cached_tokens'],
                'completion_tokens': r['completion_tokens'],
                'ttft_s': r['ttft_s'],
                'wall_decode_tps': r['wall_decode_tps'],
                'engine_decode_tps': r.get('engine_decode_tps'),
            }
            turns.append(row)
            ttfts.append(r['ttft_s'])
            if r['wall_decode_tps']:
                tps.append(r['wall_decode_tps'])

            if turn in (6, 9, 12, 14) and secrets_map and 'error' not in row:
                ask_from = [t for t in sorted(secrets_map) if t < turn]
                target = ask_from[min(len(ask_from) - 1, (turn // 3) % max(1, len(ask_from)))]
                expected = secrets_map[target]
                ok = expected in content
                recall_checks.append({
                    'ask_turn': turn,
                    'plant_turn': target,
                    'exact_ok': ok,
                    'got_preview': content[:80],
                })

    first_fail = next((c['ask_turn'] for c in recall_checks if not c['exact_ok']), None)
    n_ok = sum(1 for c in recall_checks if c['exact_ok'])
    n_tot = len(recall_checks)
    out = {
        'n_turns': len(turns),
        'secrets_planted': len(secrets_map),
        'recall_checks': recall_checks,
        'recall_rate': round(n_ok / n_tot, 4) if n_tot else None,
        'first_fail_turn': first_fail,
        'ttft_median_s': round(statistics.median(ttfts), 3) if ttfts else None,
        'decode_tps_median': round(statistics.median(tps), 2) if tps else None,
        'resources': mon.summary(),
        'turns': turns,
    }
    print(
        f"  multi-turn: recall={out['recall_rate']} first_fail={first_fail} "
        f"ttft_med={out['ttft_median_s']}s tps_med={out['decode_tps_median']} "
        f"minVRAM={out['resources']['min_vram_free_mib']}",
        flush=True,
    )
    return out


def build_growing_repo(target_tokens: int, fact_a: str, fact_b: str) -> str:
    """Synthetic repo pack with two buried facts (early + late)."""
    return pexp.build_24k_bundle(0, fact_a, fact_b, target_tokens=target_tokens)


def run_growing_repo(api_key: str, model: str, sizes: tuple[int, ...]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with pexp.ResourceMonitor(0.4) as mon:
        for target in sizes:
            bug = f'BUG_CFG_G_{secrets.token_hex(4).upper()}'
            audit = f'AUDIT_TOKEN_G_{secrets.token_hex(4).upper()}'
            prompt = build_growing_repo(target, bug, audit)
            try:
                r = chat_router(
                    api_key, model, [{'role': 'user', 'content': prompt}],
                    max_tokens=256, timeout=480, cache_prompt=False,
                )
                txt = r['content']
                row = {
                    'target_tokens': target,
                    'prompt_tokens': r['prompt_tokens'],
                    'ttft_s': r['ttft_s'],
                    'wall_s': r['wall_s'],
                    'wall_prefill_tps': r['wall_prefill_tps'],
                    'wall_decode_tps': r['wall_decode_tps'],
                    'bug_ok': bug in txt,
                    'audit_ok': audit in txt,
                    'both_ok': bug in txt and audit in txt,
                    'content_preview': txt.strip()[:160],
                }
            except Exception as exc:
                row = {'target_tokens': target, 'error': repr(exc), 'both_ok': False}
            rows.append(row)
            print(f"  growing@{target}: {json.dumps({k: v for k, v in row.items() if k != 'content_preview'})}", flush=True)
    return {
        'sizes': list(sizes),
        'rows': rows,
        'all_passed': all(r.get('both_ok') for r in rows),
        'resources': mon.summary(),
    }


def run_max_tokens_working_time(api_key: str, model: str) -> dict[str, Any]:
    prompt = (
        'Write a long, complete, well-commented Python reference implementation of a production-grade '
        'async job scheduler with: priority queues, cron-like intervals, jitter, retries with backoff, '
        'dead-letter queue, metrics hooks, graceful shutdown, and unit-test helpers. Prefer thoroughness '
        'over brevity. Output Python code only, no markdown fences if possible.'
    )
    rows: list[dict[str, Any]] = []
    with pexp.ResourceMonitor(0.4) as mon:
        for cap in MAX_TOKENS_CAPS:
            try:
                r = chat_router(
                    api_key, model, [{'role': 'user', 'content': prompt}],
                    max_tokens=cap, timeout=600, cache_prompt=False,
                )
                row = {
                    'max_tokens': cap,
                    'completion_tokens': r['completion_tokens'],
                    'finish': r['finish'],
                    'hit_cap': r['completion_tokens'] >= int(cap * 0.95) or r['finish'] == 'length',
                    'ttft_s': r['ttft_s'],
                    'wall_s': r['wall_s'],
                    'wall_decode_tps': r['wall_decode_tps'],
                    'content_chars': r.get('content_chars', len(r.get('content') or '')),
                }
            except Exception as exc:
                row = {'max_tokens': cap, 'error': repr(exc), 'hit_cap': False}
            rows.append(row)
            print(f"  max_tokens@{cap}: {json.dumps(row)}", flush=True)
    return {'rows': rows, 'resources': mon.summary()}


def run_parallel_tax(api_key: str, model: str) -> dict[str, Any]:
    """1 vs 2 concurrent multi-turn chats; measure turn-2/3 recall + cache hits."""

    def one_chat(agent_id: int, barrier: threading.Barrier | None, n_turns: int = 3) -> dict[str, Any]:
        tok = f'PAR_AGENT{agent_id}_{secrets.token_hex(4).upper()}'
        msgs: list[dict[str, Any]] = [
            {'role': 'system', 'content': 'Remember exact tokens. On recall, reply with ONLY the token.'},
            {'role': 'user', 'content': f'Plant token {tok}. Acknowledge OK.'},
        ]
        turn_rows = []
        cached = []
        for turn in range(1, n_turns + 1):
            if turn == 1:
                pass  # already planted
            elif turn == 2:
                msgs.append({'role': 'user', 'content': 'Continue: sketch a Python ring buffer in 3 bullets.'})
            else:
                msgs.append({'role': 'user', 'content': 'What was the exact planted token? Reply ONLY with it.'})
            r = chat_router(
                api_key, model, msgs, max_tokens=96, timeout=240,
                cache_prompt=True, barrier=barrier if turn == 1 else None, seed=200 + agent_id * 10 + turn,
            )
            content = (r.get('content') or '').strip()
            msgs.append({'role': 'assistant', 'content': content})
            turn_rows.append({
                'turn': turn,
                'prompt_tokens': r['prompt_tokens'],
                'cached_tokens': r['cached_tokens'],
                'ttft_s': r['ttft_s'],
                'wall_decode_tps': r['wall_decode_tps'],
                'recall_ok': (tok in content) if turn == 3 else None,
            })
            cached.append(r['cached_tokens'])
        return {
            'agent': agent_id,
            'token_planted': True,  # omit secret value
            'turns': turn_rows,
            'turn3_recall_ok': turn_rows[-1].get('recall_ok') if turn_rows else False,
            'cached_tokens_by_turn': cached,
        }

    sweeps: list[dict[str, Any]] = []
    for n in (1, 2):
        with pexp.ResourceMonitor(0.3) as mon:
            if n == 1:
                agents = [one_chat(0, None)]
            else:
                bar = threading.Barrier(2)
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    futs = [ex.submit(one_chat, i, bar) for i in range(2)]
                    agents = [f.result() for f in futs]
        recall_ok = sum(1 for a in agents if a.get('turn3_recall_ok'))
        sweeps.append({
            'concurrent': n,
            'recall_ok_count': recall_ok,
            'recall_rate': round(recall_ok / n, 4),
            'agents': agents,
            'resources': mon.summary(),
        })
        print(f"  parallel_tax N={n}: recall={recall_ok}/{n} minVRAM={sweeps[-1]['resources']['min_vram_free_mib']}", flush=True)
    return {'sweeps': sweeps}


def run_needles_router(api_key: str, model: str, targets: tuple[int, ...]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with pexp.ResourceMonitor(0.4) as mon:
        for target in targets:
            needle = secrets.token_hex(7)
            prompt = opt.make_filler_prompt(needle, target)
            try:
                r = chat_router(
                    api_key, model, [panel.message('user', prompt)],
                    max_tokens=48, timeout=480, cache_prompt=False,
                )
                got = r['content'].strip().strip('`').strip()
                vfree, _ = pexp.read_gpu_mem()
                row = {
                    'target': target,
                    'prompt_tokens': r['prompt_tokens'],
                    'ttft_s': r['ttft_s'],
                    'wall_s': r['wall_s'],
                    'wall_prefill_tps': r['wall_prefill_tps'],
                    'gpu_free_mib': vfree,
                    'exact_ok': got == needle,
                    'got_preview': r['content'].strip()[:80],
                }
            except Exception as exc:
                row = {'target': target, 'error': repr(exc), 'exact_ok': False}
            rows.append(row)
            print(f"  needle@{target}: {json.dumps({k: v for k, v in row.items() if k != 'got_preview'})}", flush=True)
    return {
        'rows': rows,
        'all_passed': all(r.get('exact_ok') for r in rows),
        'resources': mon.summary(),
    }


def run_coding_check(api_key: str, model: str) -> dict[str, Any]:
    task = panel.TASKS[0]
    prompt = panel.LANG + task[2]
    with pexp.ResourceMonitor(0.3) as mon:
        r = chat_router(
            api_key, model, [panel.message('user', prompt)],
            max_tokens=384, timeout=180, cache_prompt=False,
        )
        ok, detail = panel.code_score(r['content'], task)
    out = {
        'task': task[0],
        'passed': bool(ok),
        'detail': detail,
        'completion_tokens': r['completion_tokens'],
        'ttft_s': r['ttft_s'],
        'wall_decode_tps': r['wall_decode_tps'],
        'resources': mon.summary(),
    }
    print(f"  coding: task={task[0]} passed={ok} tps={r['wall_decode_tps']}", flush=True)
    return out


def evaluate_preset_floors(bundle: dict[str, Any]) -> dict[str, Any]:
    mins = []
    for key in ('multi_turn', 'growing_repo', 'max_tokens', 'parallel_tax', 'needles', 'coding'):
        block = bundle.get(key)
        if not block:
            continue
        if key == 'parallel_tax':
            for sw in block.get('sweeps') or []:
                if sw.get('resources'):
                    mins.append(sw['resources'])
        elif block.get('resources'):
            mins.append(block['resources'])
    if not mins:
        return floors_ok()
    merged = {
        'min_vram_free_mib': min(m['min_vram_free_mib'] for m in mins),
        'min_ram_avail_gib': min(m['min_ram_avail_gib'] for m in mins),
        'max_cgroup_swap_bytes': max(m['max_cgroup_swap_bytes'] for m in mins),
    }
    return floors_ok(merged)


# ---------------------------------------------------------------------------
# Phase A
# ---------------------------------------------------------------------------

def run_phase_a_preset(api_key: str, preset: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    alias = preset['alias']
    canonical = preset['canonical']
    print(f'\n===== PHASE A PRESET {alias} ({canonical}) =====', flush=True)
    set_gpu_state('switching', active_arm=canonical, current_run_id=f'retention-A-{alias}')
    switch_s = switch_local(canonical, run_dir)
    print(f'Switched to {canonical} in {switch_s}s', flush=True)

    slots = pexp.get_slots(api_key)
    vfree, vused = pexp.read_gpu_mem()
    out: dict[str, Any] = {
        'alias': alias,
        'canonical': canonical,
        'context': preset['context'],
        'switch_s': switch_s,
        'preflight': {
            'slot_count': len(slots),
            'slots': slots,
            'idle_vram_free_mib': vfree,
            'idle_vram_used_mib': vused,
            **pexp.read_host_mem(),
        },
    }

    # Warmup
    w = chat_router(api_key, canonical, [{'role': 'user', 'content': 'Reply with OK only.'}], max_tokens=16, timeout=60)
    out['warmup'] = {'ttft_s': w['ttft_s'], 'content': (w['content'] or '')[:32]}

    set_gpu_state('scoring', active_arm=canonical, current_run_id=f'retention-A-{alias}')
    out['multi_turn'] = run_multi_turn_soak(api_key, canonical)
    raw_sizes = GROWING_SIZES_256K if preset['is_256k'] else GROWING_SIZES_BASE
    # Leave headroom for reply tokens inside the slot context window.
    max_pack = max(8192, int(preset['context']) - 2048)
    sizes = tuple(s for s in raw_sizes if s <= max_pack)
    if not sizes:
        sizes = (min(raw_sizes[0], max_pack),)
    out['growing_repo'] = run_growing_repo(api_key, canonical, sizes)
    out['max_tokens'] = run_max_tokens_working_time(api_key, canonical)
    if preset['parallel']:
        out['parallel_tax'] = run_parallel_tax(api_key, canonical)
    needles = NEEDLES_256K if preset['is_256k'] else NEEDLES_BASE
    out['needles'] = run_needles_router(api_key, canonical, needles)
    out['coding'] = run_coding_check(api_key, canonical)
    out['floors'] = evaluate_preset_floors(out)
    out['passed_floors'] = out['floors']['passed']
    print(f'  floors: {json.dumps(out["floors"])}', flush=True)
    return out


def run_phase_a(api_key: str, run_dir: Path, dry_run: bool = False) -> dict[str, Any]:
    doc: dict[str, Any] = {
        'track': 'A',
        'started_utc': utcnow(),
        'fallback_model': FALLBACK_MODEL,
        'fallback_arm': FALLBACK_ARM,
        'presets': [],
        'status': 'running',
    }
    # Resume: keep completed presets from a prior partial receipt
    done_aliases: set[str] = set()
    if RECEIPT_A.is_file():
        try:
            prev = json.loads(RECEIPT_A.read_text(encoding='utf-8'))
            for row in prev.get('presets') or []:
                if isinstance(row, dict) and row.get('alias') and row.get('floors') is not None:
                    doc['presets'].append(row)
                    done_aliases.add(row['alias'])
            if done_aliases:
                doc['resumed_aliases'] = sorted(done_aliases)
                doc['started_utc'] = prev.get('started_utc', doc['started_utc'])
                print(f'Resuming Phase A; already have: {sorted(done_aliases)}', flush=True)
        except Exception:
            pass

    if dry_run:
        doc['status'] = 'dry-run'
        doc['planned_presets'] = [p['alias'] for p in PRESETS_A]
        doc['experiments'] = [
            'multi_turn_soak', 'growing_repo', 'max_tokens', 'parallel_tax', 'needles', 'coding', 'floors',
        ]
        write_receipt_atomic(RECEIPT_A, doc)
        return doc

    try:
        for preset in PRESETS_A:
            if preset['alias'] in done_aliases:
                print(f'Skip completed preset {preset["alias"]}', flush=True)
                continue
            row = run_phase_a_preset(api_key, preset, run_dir)
            doc['presets'].append(row)
            write_receipt_atomic(RECEIPT_A, doc)  # incremental
        doc['status'] = 'completed'
        doc['finished_utc'] = utcnow()
    except BaseException as exc:
        doc['status'] = 'error'
        doc['error'] = repr(exc)
        doc['finished_utc'] = utcnow()
        raise
    finally:
        write_receipt_atomic(RECEIPT_A, doc)
    return doc


# ---------------------------------------------------------------------------
# Phase A2 — direct Strata >256K ladder
# ---------------------------------------------------------------------------

def build_a2_candidate(
    max_context: int,
    *,
    kv_resident: int = 16384,
    vram_reserve_mib: int = 2048,
    label: str | None = None,
) -> dict[str, Any]:
    name = label or f'gt256k-{max_context}'
    # Based on sealed 256K arm mtp1-sp4-kvk8v4-vr2048-pw13-pleram + kv-resident
    # Note: 256K sealed arm has no mq4all / batch-mtp (solo parallel=1)
    return opt.build_strata_candidate(
        name,
        parallel=1,
        max_context=max_context,
        kv='k8v4',
        vram_reserve_mib=vram_reserve_mib,
        kv_resident=kv_resident,
        pool_workers=13,
        ple_io='ram',
        mtp_q4='',  # sealed 256k arm does not use mq4all
        spec=4,
        batch_mtp=False,
        model_name=f'qwen4-strata-trial-{max_context}',
    )


def run_solo_decode(api_key: str, model: str) -> dict[str, Any]:
    prompt = (
        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 LRU cache with TTL. Output code only.'
    )
    r = opt.sse_chat_direct(
        api_key, model, [panel.message('user', prompt)], max_tokens=320, timeout=240,
    )
    return {
        'completion_tokens': r['completion_tokens'],
        'ttft_s': r['ttft_s'],
        'wall_decode_tps': r['wall_decode_tps'],
        'engine_decode_tps': r.get('engine_decode_tps'),
        'finish': r['finish'],
    }


def run_a2_rung(
    api_key: str,
    work_dir: Path,
    rung: dict[str, Any],
) -> dict[str, Any]:
    """Try a context size with floor-aware kv_resident / vram_reserve bumps."""
    label = rung['label']
    max_ctx = rung['max_context']
    print(f'\n===== PHASE A2 RUNG {label} (max_context={max_ctx}) =====', flush=True)

    attempts: list[dict[str, Any]] = []
    configs = [
        {'kv_resident': 16384, 'vram_reserve_mib': 2048},
        {'kv_resident': 16384, 'vram_reserve_mib': 2304},
        {'kv_resident': 32768, 'vram_reserve_mib': 2304},
        {'kv_resident': 32768, 'vram_reserve_mib': 2560},
    ]

    last_err = None
    for cfg in configs:
        cand = build_a2_candidate(max_ctx, **cfg, label=f'{label}-kvr{cfg["kv_resident"]}-vr{cfg["vram_reserve_mib"]}')
        run_dir = work_dir / f'A2_{cand["name"]}_{time.monotonic_ns()}'
        attempt: dict[str, Any] = {
            'config': cfg,
            'candidate': cand['name'],
            'max_context': max_ctx,
            'base_arm': A2_BASE_ARM,
        }
        set_gpu_state('switching', active_arm=cand['name'], current_run_id=run_dir.name)
        try:
            with opt.DirectStrataServer(cand, api_key, run_dir, startup_timeout_s=360.0) as srv:
                attempt['load_s'] = srv.load_s
                attempt['slots'] = srv.slots
                idle = floors_ok()
                attempt['idle_floors'] = idle
                if not idle['passed']:
                    attempt['status'] = 'idle_floor_fail'
                    attempts.append(attempt)
                    print(f'  idle floors FAIL with {cfg}: {idle}', flush=True)
                    continue

                set_gpu_state('scoring', active_arm=cand['name'], current_run_id=run_dir.name)
                model = cand['model_name']

                # Warmup
                opt.sse_chat_direct(
                    api_key, model, [panel.message('user', 'Reply OK.')], max_tokens=8, timeout=60,
                )

                with pexp.ResourceMonitor(0.4) as mon:
                    attempt['solo_decode'] = run_solo_decode(api_key, model)
                    print(f"  solo decode: {attempt['solo_decode']}", flush=True)

                    if rung['full_suite']:
                        # Multi-turn soak (shorter for huge ctx — still real)
                        secrets_map = {t: plant_secret(t) for t in (1, 4, 7)}
                        msgs = [{'role': 'system', 'content': 'Remember exact SECRET tokens. Recall with ONLY the token.'}]
                        recall_ok = []
                        for turn in range(1, 10):
                            if turn in secrets_map:
                                u = f'Turn {turn}: plant {secrets_map[turn]}. Ack OK.'
                            elif turn in (5, 8, 9):
                                tgt = sorted(t for t in secrets_map if t < turn)[-1]
                                u = f'Turn {turn}: exact token from turn {tgt}? ONLY the token.'
                            else:
                                u = f'Turn {turn}: one sentence on Python deque use.'
                            msgs.append({'role': 'user', 'content': u})
                            rr = opt.sse_chat_direct(api_key, model, msgs, max_tokens=64, timeout=300)
                            msgs.append({'role': 'assistant', 'content': rr['content']})
                            if turn in (5, 8, 9):
                                tgt = sorted(t for t in secrets_map if t < turn)[-1]
                                recall_ok.append(secrets_map[tgt] in rr['content'])
                        attempt['multi_turn'] = {
                            'recall_rate': round(sum(recall_ok) / len(recall_ok), 4) if recall_ok else None,
                            'checks': len(recall_ok),
                            'oks': sum(recall_ok),
                        }
                        print(f"  multi-turn: {attempt['multi_turn']}", flush=True)

                        # Growing-repo
                        grow_rows = []
                        for gsize in rung['growing']:
                            bug = f'BUG_CFG_A2_{secrets.token_hex(4).upper()}'
                            audit = f'AUDIT_TOKEN_A2_{secrets.token_hex(4).upper()}'
                            prompt = build_growing_repo(gsize, bug, audit)
                            gr = opt.sse_chat_direct(
                                api_key, model, [panel.message('user', prompt)], max_tokens=256, timeout=900,
                            )
                            grow_rows.append({
                                'target_tokens': gsize,
                                'prompt_tokens': gr['prompt_tokens'],
                                'ttft_s': gr['ttft_s'],
                                'both_ok': bug in gr['content'] and audit in gr['content'],
                            })
                            print(f"  growing@{gsize}: {grow_rows[-1]}", flush=True)
                        attempt['growing_repo'] = {'rows': grow_rows, 'all_passed': all(x['both_ok'] for x in grow_rows)}

                        # Light coding
                        task = panel.TASKS[1]
                        cr = opt.sse_chat_direct(
                            api_key, model, [panel.message('user', panel.LANG + task[2])],
                            max_tokens=384, timeout=180,
                        )
                        cok, cdet = panel.code_score(cr['content'], task)
                        attempt['coding'] = {'task': task[0], 'passed': bool(cok), 'detail': cdet}

                    # Needles
                    attempt['needles'] = opt.run_long_needles_direct(api_key, model, list(rung['needles']))
                    needles_ok = all(n.get('exact_ok') and n.get('gpu_free_mib', 0) >= VRAM_FLOOR_MIB for n in attempt['needles'])

                attempt['resources'] = mon.summary()
                attempt['floors'] = floors_ok(attempt['resources'])
                gates = {
                    'slots_n_ctx_ok': all(int(s.get('n_ctx', 0)) == max_ctx for s in srv.slots),
                    'solo_decode_ok': attempt['solo_decode']['completion_tokens'] > 0,
                    'needles_ok': needles_ok,
                    'floors_ok': attempt['floors']['passed'],
                }
                if rung['full_suite']:
                    gates['multi_turn_ok'] = (attempt.get('multi_turn') or {}).get('recall_rate', 0) is not None
                    gates['growing_ok'] = (attempt.get('growing_repo') or {}).get('all_passed', False)
                    gates['coding_ok'] = (attempt.get('coding') or {}).get('passed', False)
                attempt['gates'] = gates
                attempt['qualified'] = all(gates.values()) and attempt['floors']['passed']
                attempt['status'] = 'qualified' if attempt['qualified'] else 'failed_gates'
                attempts.append(attempt)
                print(f"  rung {label} result: qualified={attempt['qualified']} gates={gates} floors={attempt['floors']}", flush=True)
                if attempt['qualified']:
                    return {'label': label, 'max_context': max_ctx, 'qualified': True, 'winning_config': cfg, 'attempts': attempts, 'best': attempt}
                # If floors failed, try next bump; else stop this rung as failed
                if not attempt['floors']['passed']:
                    continue
                return {'label': label, 'max_context': max_ctx, 'qualified': False, 'winning_config': None, 'attempts': attempts, 'best': attempt}
        except Exception as exc:
            last_err = repr(exc)
            attempt['status'] = 'boot_error'
            attempt['error'] = last_err
            attempts.append(attempt)
            print(f'  boot/run error with {cfg}: {last_err[:400]}', flush=True)
            # Floor-related boot failures → try next bump
            continue

    return {
        'label': label,
        'max_context': max_ctx,
        'qualified': False,
        'winning_config': None,
        'attempts': attempts,
        'best': attempts[-1] if attempts else None,
        'error': last_err,
    }


def run_phase_a2(api_key: str, work_dir: Path, dry_run: bool = False) -> dict[str, Any]:
    doc: dict[str, Any] = {
        'track': 'A2',
        'started_utc': utcnow(),
        'base_arm': A2_BASE_ARM,
        'sealed_binary': str(opt._QWEN4_STRATA_EXE),
        'fallback_model': FALLBACK_MODEL,
        'fallback_arm': FALLBACK_ARM,
        'rungs': [],
        'status': 'running',
        'ladder_aborted': False,
    }
    if dry_run:
        doc['status'] = 'dry-run'
        doc['planned_ladder'] = [r['label'] for r in A2_LADDER]
        write_receipt_atomic(RECEIPT_A2, doc)
        return doc

    missing = opt.validate_runtime_files()
    if missing:
        doc['status'] = 'error'
        doc['error'] = f'missing_runtime_files:{missing[:8]}'
        write_receipt_atomic(RECEIPT_A2, doc)
        raise RuntimeError(doc['error'])

    try:
        # Stop picker-local so we can bind :8080 directly
        print('Stopping picker-local.service for direct Strata trials...', flush=True)
        opt.stop_picker_local(timeout_s=60.0)

        for rung in A2_LADDER:
            result = run_a2_rung(api_key, work_dir, rung)
            doc['rungs'].append(result)
            write_receipt_atomic(RECEIPT_A2, doc)
            if not result.get('qualified'):
                doc['ladder_aborted'] = True
                doc['abort_at'] = rung['label']
                print(f"Ladder hard-abort at {rung['label']} (not qualified)", flush=True)
                break
            # Only continue to next rung if qualified
        else:
            doc['ladder_aborted'] = False

        doc['status'] = 'completed'
        doc['finished_utc'] = utcnow()
        # Summary flags
        by = {r['label']: r.get('qualified') for r in doc['rungs']}
        doc['summary'] = {
            '512k_pass': bool(by.get('512k')),
            '768k_pass': bool(by.get('768k')),
            '1m_pass': bool(by.get('1m')),
        }
    except BaseException as exc:
        doc['status'] = 'error'
        doc['error'] = repr(exc)
        doc['finished_utc'] = utcnow()
        raise
    finally:
        write_receipt_atomic(RECEIPT_A2, doc)
    return doc


# ---------------------------------------------------------------------------
# Phase C — UD-Q4_K_XL @ 256K vs Strata + Q4_K_M controls
# ---------------------------------------------------------------------------

GROWING_SIZES_C = (80000, 160000, 240000)
NEEDLES_C = (128000, 250000)
MULTI_TURN_C = 12
_KV_C = {'q8': ('q8_0', 'q8_0'), 'q8q4': ('q8_0', 'q4_0'), 'q4': ('q4_0', 'q4_0')}

ChatFn = Callable[..., dict[str, Any]]


class DirectLlamaServer:
    """Launch llama-server (b12977) directly on 127.0.0.1:8080 for XL trial arms."""

    def __init__(
        self,
        *,
        weights: Path,
        model_alias: str,
        api_key: str,
        run_dir: Path,
        ncmoe: int,
        threads: int,
        ubatch: int,
        kv: str,
        context: int = 262144,
        mtp_path: Path | None = None,
        mtp_n: int = 0,
        startup_timeout_s: float = 420.0,
    ):
        self.weights = weights
        self.model_alias = model_alias
        self.api_key = api_key
        self.run_dir = run_dir
        self.ncmoe = ncmoe
        self.threads = threads
        self.ubatch = ubatch
        self.kv = kv
        self.context = context
        self.mtp_path = mtp_path
        self.mtp_n = mtp_n
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen | None = None
        self.log_fh = None
        self.server_log = run_dir / 'llama-server.log'
        self.load_s = 0.0
        self.slots: list[dict] = []
        self.argv: list[str] = []

    def _build_argv(self, key_file: Path) -> list[str]:
        ctk, ctv = _KV_C[self.kv]
        args = [
            str(_LLAMA_SERVER),
            '-m', str(self.weights),
            '-a', self.model_alias,
            '--api-key-file', str(key_file),
            '--host', opt.DIRECT_HOST,
            '--port', str(opt.DIRECT_PORT),
            '--offline', '--no-webui', '--slots', '--jinja', '--fit', 'off',
            '-ngl', 'all', '-fa', 'on',
            '-ncmoe', str(self.ncmoe),
            '-t', str(self.threads),
            '-ub', str(self.ubatch),
            '-b', '512',
            '-np', '1',
            '-c', str(self.context),
            '-ctk', ctk, '-ctv', ctv,
            '--device', 'CUDA0',
            '--load-mode', 'mmap',
            '--lazy-mode', 'on',
            '--no-repack',
            '--no-mmproj',
            '--reasoning-format', 'deepseek',
        ]
        if self.mtp_n and self.mtp_path is not None:
            args += [
                '--spec-type', 'draft-mtp',
                '--spec-draft-model', str(self.mtp_path),
                '--spec-draft-n-max', str(self.mtp_n),
            ]
        else:
            args += ['--spec-type', 'none']
        return args

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                tail = self.server_log.read_text(encoding='utf-8', errors='replace')[-2000:] if self.server_log.is_file() else ''
                raise RuntimeError(f'DirectLlama exited early rc={self.proc.returncode}\n{tail}')
            try:
                with closing(http.client.HTTPConnection(opt.DIRECT_HOST, opt.DIRECT_PORT, timeout=2)) as conn:
                    conn.request('GET', '/health')
                    resp = conn.getresponse()
                    resp.read()
                    if resp.status == 200:
                        conn.request('GET', '/slots', headers={'Authorization': 'Bearer ' + self.api_key})
                        sresp = conn.getresponse()
                        sraw = sresp.read()
                        if sresp.status == 200:
                            rows = json.loads(sraw)
                            if rows:
                                self.slots = rows
                                return
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f'DirectLlama did not become healthy within {self.startup_timeout_s}s')

    def start(self) -> 'DirectLlamaServer':
        self.run_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(self.run_dir, 0o700)
        key_file = self.run_dir / 'api-key'
        key_file.write_text(self.api_key + '\n', encoding='utf-8')
        os.chmod(key_file, 0o600)
        self.argv = self._build_argv(key_file)
        env = {
            'HOME': str(self.run_dir),
            'PATH': '/usr/bin:/bin',
            'CUDA_VISIBLE_DEVICES': '0',
            'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
            'HF_HUB_OFFLINE': '1',
            'LD_LIBRARY_PATH': f'{_LLAMA_RUNTIME}:{_CUDA_LIB}',
        }
        self.log_fh = self.server_log.open('wb')
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            self.argv,
            cwd=str(self.run_dir),
            env=env,
            stdout=self.log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            self._wait_ready()
        except Exception:
            self.stop()
            raise
        self.load_s = round(time.monotonic() - t0, 2)
        if not all(int(s.get('n_ctx', 0)) == self.context for s in self.slots):
            self.stop()
            raise RuntimeError(f'slot n_ctx mismatch: expected {self.context}, got {self.slots}')
        return self

    def stop(self) -> None:
        if self.proc is not None:
            pgid = None
            try:
                pgid = os.getpgid(self.proc.pid)
            except OSError:
                pgid = None
            if self.proc.poll() is None:
                try:
                    if pgid is not None:
                        os.killpg(pgid, signal.SIGTERM)
                    else:
                        self.proc.terminate()
                except OSError:
                    pass
                try:
                    self.proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    try:
                        if pgid is not None:
                            os.killpg(pgid, signal.SIGKILL)
                        else:
                            self.proc.kill()
                    except OSError:
                        pass
                    self.proc.wait(timeout=10)
            self.proc = None
        if self.log_fh is not None:
            try:
                self.log_fh.close()
            except Exception:
                pass
            self.log_fh = None
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if not opt.port_is_open(opt.DIRECT_HOST, opt.DIRECT_PORT) and not opt.read_gpu_compute_pids():
                break
            time.sleep(0.25)

    def __enter__(self) -> 'DirectLlamaServer':
        return self.start()

    def __exit__(self, *args) -> None:
        self.stop()


def chat_direct_effort_off(
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    timeout: int = 360,
    cache_prompt: bool = True,
    barrier: threading.Barrier | None = None,
    seed: int = 173,
) -> dict[str, Any]:
    extra = {
        'cache_prompt': cache_prompt,
        'chat_template_kwargs': {'enable_thinking': False},
        'temperature': 0.0,
        'seed': seed,
    }
    return opt.sse_chat_direct(
        api_key, model, messages, max_tokens=max_tokens, timeout=timeout, extra=extra, barrier=barrier,
    )


def run_multi_turn_soak_fn(chat: ChatFn, model: str, *, n_turns: int = MULTI_TURN_C) -> dict[str, Any]:
    secrets_map: dict[int, str] = {t: plant_secret(t) for t in SECRET_TURNS if t <= n_turns}
    messages: list[dict[str, Any]] = [
        {
            'role': 'system',
            'content': (
                'You are a careful coding assistant. Remember exact opaque tokens the user plants '
                '(format SECRET_T...). When asked to recall, reply with ONLY the exact token(s).'
            ),
        }
    ]
    turns: list[dict[str, Any]] = []
    recall_checks: list[dict[str, Any]] = []
    ttfts: list[float] = []
    tps: list[float] = []
    recall_ask_turns = tuple(t for t in (6, 9, 12) if t <= n_turns)

    with pexp.ResourceMonitor(0.4) as mon:
        for turn in range(1, n_turns + 1):
            if turn in secrets_map:
                user = (
                    f'Turn {turn}: Plant this opaque project token for later exact recall: '
                    f'{secrets_map[turn]}. Acknowledge with OK and the token once.'
                )
            elif turn in recall_ask_turns and secrets_map:
                ask_from = [t for t in sorted(secrets_map) if t < turn]
                target = ask_from[min(len(ask_from) - 1, (turn // 3) % max(1, len(ask_from)))]
                user = (
                    f'Turn {turn}: What was the exact opaque project token planted at turn {target}? '
                    f'Reply with ONLY that token, nothing else.'
                )
            else:
                user = (
                    f'Turn {turn}: Continue the coding session. Briefly note one refactor idea for a '
                    f'Python LRU cache (2 sentences max). Do not invent secret tokens.'
                )
            messages.append({'role': 'user', 'content': user})
            try:
                r = chat(model=model, messages=messages, max_tokens=128, timeout=240, cache_prompt=True)
            except Exception as exc:
                turns.append({'turn': turn, 'error': repr(exc)})
                break
            content = (r.get('content') or '').strip()
            messages.append({'role': 'assistant', 'content': content})
            row = {
                'turn': turn,
                'prompt_tokens': r['prompt_tokens'],
                'cached_tokens': r['cached_tokens'],
                'completion_tokens': r['completion_tokens'],
                'ttft_s': r['ttft_s'],
                'wall_decode_tps': r['wall_decode_tps'],
                'engine_decode_tps': r.get('engine_decode_tps'),
            }
            turns.append(row)
            ttfts.append(r['ttft_s'])
            if r['wall_decode_tps']:
                tps.append(r['wall_decode_tps'])
            if turn in recall_ask_turns and secrets_map and 'error' not in row:
                ask_from = [t for t in sorted(secrets_map) if t < turn]
                target = ask_from[min(len(ask_from) - 1, (turn // 3) % max(1, len(ask_from)))]
                expected = secrets_map[target]
                recall_checks.append({
                    'ask_turn': turn,
                    'plant_turn': target,
                    'exact_ok': expected in content,
                    'got_preview': content[:80],
                })

    first_fail = next((c['ask_turn'] for c in recall_checks if not c['exact_ok']), None)
    n_ok = sum(1 for c in recall_checks if c['exact_ok'])
    n_tot = len(recall_checks)
    out = {
        'n_turns': len(turns),
        'secrets_planted': len(secrets_map),
        'recall_checks': recall_checks,
        'recall_rate': round(n_ok / n_tot, 4) if n_tot else None,
        'first_fail_turn': first_fail,
        'ttft_median_s': round(statistics.median(ttfts), 3) if ttfts else None,
        'decode_tps_median': round(statistics.median(tps), 2) if tps else None,
        'resources': mon.summary(),
        'turns': turns,
    }
    print(
        f"  multi-turn: recall={out['recall_rate']} first_fail={first_fail} "
        f"ttft_med={out['ttft_median_s']}s tps_med={out['decode_tps_median']}",
        flush=True,
    )
    return out


def run_growing_repo_fn(chat: ChatFn, model: str, sizes: tuple[int, ...]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with pexp.ResourceMonitor(0.4) as mon:
        for target in sizes:
            bug = f'BUG_CFG_G_{secrets.token_hex(4).upper()}'
            audit = f'AUDIT_TOKEN_G_{secrets.token_hex(4).upper()}'
            prompt = build_growing_repo(target, bug, audit)
            try:
                r = chat(
                    model=model, messages=[{'role': 'user', 'content': prompt}],
                    max_tokens=256, timeout=600, cache_prompt=False,
                )
                txt = r['content']
                row = {
                    'target_tokens': target,
                    'prompt_tokens': r['prompt_tokens'],
                    'ttft_s': r['ttft_s'],
                    'wall_s': r['wall_s'],
                    'wall_prefill_tps': r['wall_prefill_tps'],
                    'wall_decode_tps': r['wall_decode_tps'],
                    'bug_ok': bug in txt,
                    'audit_ok': audit in txt,
                    'both_ok': bug in txt and audit in txt,
                    'content_preview': txt.strip()[:160],
                }
            except Exception as exc:
                row = {'target_tokens': target, 'error': repr(exc), 'both_ok': False}
            rows.append(row)
            print(f"  growing@{target}: {json.dumps({k: v for k, v in row.items() if k != 'content_preview'})}", flush=True)
    return {
        'sizes': list(sizes),
        'rows': rows,
        'all_passed': all(r.get('both_ok') for r in rows),
        'resources': mon.summary(),
    }


def run_needles_fn(chat: ChatFn, model: str, targets: tuple[int, ...]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with pexp.ResourceMonitor(0.4) as mon:
        for target in targets:
            needle = secrets.token_hex(7)
            prompt = opt.make_filler_prompt(needle, target)
            try:
                r = chat(
                    model=model, messages=[panel.message('user', prompt)],
                    max_tokens=48, timeout=600, cache_prompt=False,
                )
                got = r['content'].strip().strip('`').strip()
                vfree, _ = pexp.read_gpu_mem()
                row = {
                    'target': target,
                    'prompt_tokens': r['prompt_tokens'],
                    'ttft_s': r['ttft_s'],
                    'wall_s': r['wall_s'],
                    'wall_prefill_tps': r['wall_prefill_tps'],
                    'gpu_free_mib': vfree,
                    'exact_ok': got == needle,
                    'got_preview': r['content'].strip()[:80],
                }
            except Exception as exc:
                row = {'target': target, 'error': repr(exc), 'exact_ok': False}
            rows.append(row)
            print(f"  needle@{target}: {json.dumps({k: v for k, v in row.items() if k != 'got_preview'})}", flush=True)
    return {
        'rows': rows,
        'all_passed': all(r.get('exact_ok') for r in rows),
        'resources': mon.summary(),
    }


def run_coding_fn(chat: ChatFn, model: str) -> dict[str, Any]:
    task = panel.TASKS[0]
    prompt = panel.LANG + task[2]
    with pexp.ResourceMonitor(0.3) as mon:
        r = chat(
            model=model, messages=[panel.message('user', prompt)],
            max_tokens=384, timeout=180, cache_prompt=False,
        )
        ok, detail = panel.code_score(r['content'], task)
    out = {
        'task': task[0],
        'passed': bool(ok),
        'detail': detail,
        'completion_tokens': r['completion_tokens'],
        'ttft_s': r['ttft_s'],
        'wall_decode_tps': r['wall_decode_tps'],
        'resources': mon.summary(),
    }
    print(f"  coding: task={task[0]} passed={ok} tps={r['wall_decode_tps']}", flush=True)
    return out


def run_solo_decode_fn(chat: ChatFn, model: str) -> dict[str, Any]:
    prompt = (
        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 LRU cache with TTL. Output code only.'
    )
    with pexp.ResourceMonitor(0.3) as mon:
        r = chat(
            model=model, messages=[panel.message('user', prompt)],
            max_tokens=320, timeout=240, cache_prompt=False,
        )
    out = {
        'completion_tokens': r['completion_tokens'],
        'ttft_s': r['ttft_s'],
        'wall_decode_tps': r['wall_decode_tps'],
        'engine_decode_tps': r.get('engine_decode_tps'),
        'finish': r.get('finish'),
        'resources': mon.summary(),
    }
    print(f"  solo_decode: tps={out['wall_decode_tps']} ttft={out['ttft_s']}", flush=True)
    return out


def evaluate_c_floors(bundle: dict[str, Any]) -> dict[str, Any]:
    mins = []
    for key in ('multi_turn', 'growing_repo', 'needles', 'coding', 'solo_decode'):
        block = bundle.get(key)
        if block and block.get('resources'):
            mins.append(block['resources'])
    if not mins:
        return floors_ok()
    merged = {
        'min_vram_free_mib': min(m['min_vram_free_mib'] for m in mins),
        'min_ram_avail_gib': min(m['min_ram_avail_gib'] for m in mins),
        'max_cgroup_swap_bytes': max(m['max_cgroup_swap_bytes'] for m in mins),
    }
    return floors_ok(merged)


def run_lean_suite(chat: ChatFn, model: str) -> dict[str, Any]:
    """Lean Track-C suite: multi-turn + growing + needles + solo + coding + floors."""
    out: dict[str, Any] = {}
    # Warmup
    w = chat(model=model, messages=[{'role': 'user', 'content': 'Reply with OK only.'}], max_tokens=16, timeout=90, cache_prompt=False)
    out['warmup'] = {'ttft_s': w['ttft_s'], 'content': (w.get('content') or '')[:32]}
    out['multi_turn'] = run_multi_turn_soak_fn(chat, model, n_turns=MULTI_TURN_C)
    out['growing_repo'] = run_growing_repo_fn(chat, model, GROWING_SIZES_C)
    out['needles'] = run_needles_fn(chat, model, NEEDLES_C)
    out['solo_decode'] = run_solo_decode_fn(chat, model)
    out['coding'] = run_coding_fn(chat, model)
    out['floors'] = evaluate_c_floors(out)
    out['passed_floors'] = out['floors']['passed']
    print(f'  floors: {json.dumps(out["floors"])}', flush=True)
    return out


def import_track_a_control(alias: str) -> dict[str, Any] | None:
    """Reuse Track A 256K control metrics when present (same-day sealed preset suite)."""
    if not RECEIPT_A.is_file():
        return None
    try:
        prev = json.loads(RECEIPT_A.read_text(encoding='utf-8'))
    except Exception:
        return None
    for row in prev.get('presets') or []:
        if row.get('alias') != alias:
            continue
        # Remap growing to C sizes if A had extras; keep needle 128K/250K
        grow_rows = [
            r for r in (row.get('growing_repo') or {}).get('rows') or []
            if r.get('target_tokens') in GROWING_SIZES_C
        ]
        needle_rows = [
            r for r in (row.get('needles') or {}).get('rows') or []
            if r.get('target') in NEEDLES_C
        ]
        mt = row.get('multi_turn') or {}
        coding = row.get('coding') or {}
        # Approximate solo decode from coding / max_tokens if no dedicated solo
        solo = {
            'completion_tokens': coding.get('completion_tokens'),
            'ttft_s': coding.get('ttft_s'),
            'wall_decode_tps': coding.get('wall_decode_tps'),
            'source': 'track_a_coding_proxy',
        }
        return {
            'alias': alias,
            'canonical': row.get('canonical'),
            'context': row.get('context', 262144),
            'source': 'track_a_reuse',
            'track_a_started_utc': prev.get('started_utc'),
            'multi_turn': {
                'recall_rate': mt.get('recall_rate'),
                'first_fail_turn': mt.get('first_fail_turn'),
                'ttft_median_s': mt.get('ttft_median_s'),
                'decode_tps_median': mt.get('decode_tps_median'),
                'n_turns': mt.get('n_turns'),
                'recall_checks': mt.get('recall_checks'),
                'resources': mt.get('resources'),
            },
            'growing_repo': {
                'sizes': [r.get('target_tokens') for r in grow_rows],
                'rows': grow_rows,
                'all_passed': all(r.get('both_ok') for r in grow_rows) if grow_rows else False,
                'resources': (row.get('growing_repo') or {}).get('resources'),
            },
            'needles': {
                'rows': needle_rows,
                'all_passed': all(r.get('exact_ok') for r in needle_rows) if needle_rows else False,
                'resources': (row.get('needles') or {}).get('resources'),
            },
            'solo_decode': solo,
            'coding': coding,
            'floors': row.get('floors'),
            'passed_floors': row.get('passed_floors'),
            'preflight': row.get('preflight'),
        }
    return None


def summarize_arm(row: dict[str, Any]) -> dict[str, Any]:
    mt = row.get('multi_turn') or {}
    needles = row.get('needles') or {}
    grow = row.get('growing_repo') or {}
    coding = row.get('coding') or {}
    solo = row.get('solo_decode') or {}
    floors = row.get('floors') or {}
    return {
        'alias': row.get('alias') or row.get('canonical'),
        'recall_rate': mt.get('recall_rate'),
        'first_fail_turn': mt.get('first_fail_turn'),
        'decode_tps_median': mt.get('decode_tps_median'),
        'solo_decode_tps': solo.get('wall_decode_tps'),
        'solo_ttft_s': solo.get('ttft_s'),
        'coding_passed': coding.get('passed'),
        'coding_tps': coding.get('wall_decode_tps'),
        'growing_all_passed': grow.get('all_passed'),
        'needles_all_passed': needles.get('all_passed'),
        'needle_detail': [(r.get('target'), r.get('exact_ok')) for r in (needles.get('rows') or [])],
        'floors_passed': floors.get('passed') if floors else row.get('passed_floors'),
        'vram_free_mib': floors.get('vram_free_mib'),
        'source': row.get('source', 'live'),
    }


def judge_xl_vs_strata(xl: dict[str, Any], strata: dict[str, Any]) -> dict[str, Any]:
    """Rubric: XL wins only if quality matches/beats Strata 256k AND speed not catastrophic."""
    sx = summarize_arm(xl)
    ss = summarize_arm(strata)
    reasons: list[str] = []
    quality_ok = True

    xl_recall = sx.get('recall_rate')
    st_recall = ss.get('recall_rate')
    if xl_recall is None or (st_recall is not None and xl_recall < st_recall):
        quality_ok = False
        reasons.append(f"recall {xl_recall} < strata {st_recall}")
    if not sx.get('needles_all_passed'):
        quality_ok = False
        reasons.append('needles failed')
    if not sx.get('floors_passed'):
        quality_ok = False
        reasons.append('floors failed')
    if sx.get('growing_all_passed') is False and ss.get('growing_all_passed'):
        quality_ok = False
        reasons.append('growing-repo worse than strata')
    if sx.get('coding_passed') is False and ss.get('coding_passed'):
        quality_ok = False
        reasons.append('coding failed while strata passed')

    xl_speed = sx.get('solo_decode_tps') or sx.get('decode_tps_median') or 0
    st_speed = ss.get('solo_decode_tps') or ss.get('decode_tps_median') or 0
    speed_catastrophic = xl_speed < 150
    speed_note = f'xl_tps={xl_speed} strata_tps={st_speed} floor150={not speed_catastrophic}'

    # Strata already has recall 1.00 — XL must at least match quality and preferably improve something.
    improves = False
    if quality_ok:
        if (xl_recall or 0) > (st_recall or 0):
            improves = True
            reasons.append('higher recall than strata')
        if xl_speed > st_speed * 1.05:
            improves = True
            reasons.append('materially faster than strata')
        if sx.get('vram_free_mib') and ss.get('vram_free_mib') and sx['vram_free_mib'] > ss['vram_free_mib'] + 200:
            improves = True
            reasons.append('meaningfully more free VRAM')
        # Matching-only with much worse speed is a non-win
        if not improves and xl_speed < st_speed * 0.6:
            reasons.append('quality only matches; speed much worse → non-win')
            quality_ok = True  # still matched quality
            improves = False

    accept = bool(quality_ok and not speed_catastrophic and improves)
    if quality_ok and not speed_catastrophic and not improves:
        verdict = 'REJECT keep Strata 256k'
        reasons.append('no measurable improvement over Strata (already recall 1.00 / needles PASS)')
    elif accept:
        verdict = 'ACCEPT XL'
    else:
        verdict = 'REJECT keep Strata 256k'
        if speed_catastrophic:
            reasons.append('speed catastrophic (<150 tok/s)')

    return {
        'verdict': verdict,
        'accept_xl': accept,
        'quality_ok': quality_ok,
        'improves_something': improves,
        'speed_catastrophic': speed_catastrophic,
        'speed_note': speed_note,
        'reasons': reasons,
        'xl_summary': sx,
        'strata_summary': ss,
        'seal_recommended': False,  # prefer receipt+recommendation; seal only on unambiguous win
    }


def run_phase_c_control_router(
    api_key: str,
    *,
    alias: str,
    canonical: str,
    run_dir: Path,
    reuse_track_a: bool,
) -> dict[str, Any]:
    if reuse_track_a:
        reused = import_track_a_control(alias)
        if reused and reused.get('floors') is not None:
            print(f'Reusing Track A metrics for control {alias}', flush=True)
            return reused

    print(f'\n===== PHASE C CONTROL {alias} ({canonical}) =====', flush=True)
    set_gpu_state('switching', active_arm=canonical, current_run_id=f'retention-C-{alias}')
    switch_s = switch_local(canonical, run_dir)
    print(f'Switched to {canonical} in {switch_s}s', flush=True)
    slots = pexp.get_slots(api_key)
    vfree, vused = pexp.read_gpu_mem()
    out: dict[str, Any] = {
        'alias': alias,
        'canonical': canonical,
        'context': 262144,
        'source': 'live',
        'switch_s': switch_s,
        'preflight': {
            'slot_count': len(slots),
            'slots': slots,
            'idle_vram_free_mib': vfree,
            'idle_vram_used_mib': vused,
            **pexp.read_host_mem(),
        },
    }

    def chat(**kwargs):
        return chat_router(api_key, kwargs.pop('model'), **kwargs)

    set_gpu_state('scoring', active_arm=canonical, current_run_id=f'retention-C-{alias}')
    out.update(run_lean_suite(chat, canonical))
    return out


def wait_gpu_clear(min_free_mib: int = 20000, timeout_s: float = 90.0) -> int:
    """Wait until GPU compute apps drain and free VRAM recovers (between XL boot attempts)."""
    deadline = time.monotonic() + timeout_s
    last = 0
    while time.monotonic() < deadline:
        last, _ = pexp.read_gpu_mem()
        pids = opt.read_gpu_compute_pids()
        port_busy = opt.port_is_open(opt.DIRECT_HOST, opt.DIRECT_PORT)
        if last >= min_free_mib and not pids and not port_busy:
            return last
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
            except OSError:
                pass
        time.sleep(1.0)
    last, _ = pexp.read_gpu_mem()
    return last


def run_phase_c_xl_direct(api_key: str, work_dir: Path) -> dict[str, Any]:
    print('\n===== PHASE C CANDIDATE UD-Q4_K_XL @ 256K (direct llama.cpp) =====', flush=True)
    missing = []
    for p in (_LLAMA_SERVER, _XL_WEIGHTS, _XL_MTP):
        if not p.is_file():
            missing.append(str(p))
    if missing:
        raise FileNotFoundError(f'XL/runtime missing: {missing}')

    print('Stopping picker-local.service for direct llama XL trial...', flush=True)
    try:
        opt.stop_picker_local(timeout_s=60.0)
    except Exception as exc:
        print(f'  stop_picker_local: {exc!r}; forcing GPU clear', flush=True)
        subprocess.run(['systemctl', '--user', 'stop', 'picker-local.service'], check=False, timeout=30)
    cleared = wait_gpu_clear()
    print(f'  GPU clear: free_mib={cleared}', flush=True)

    attempts: list[dict[str, Any]] = []
    last_err = None
    for boot in XL_BOOT_ATTEMPTS:
        pre = wait_gpu_clear()
        print(f"  pre-boot free_mib={pre} for {boot['label']}", flush=True)
        run_dir = work_dir / f'C_xl_{boot["label"]}_{time.monotonic_ns()}'
        attempt: dict[str, Any] = {'boot': boot, 'run_dir': str(run_dir), 'pre_free_mib': pre}
        set_gpu_state('switching', active_arm=boot['label'], current_run_id=run_dir.name)
        try:
            with DirectLlamaServer(
                weights=_XL_WEIGHTS,
                model_alias=_XL_MODEL_ALIAS,
                api_key=api_key,
                run_dir=run_dir,
                ncmoe=boot['ncmoe'],
                threads=boot['threads'],
                ubatch=boot['ubatch'],
                kv=boot['kv'],
                context=262144,
                mtp_path=_XL_MTP if boot['mtp_n'] else None,
                mtp_n=boot['mtp_n'],
            ) as srv:
                attempt['load_s'] = srv.load_s
                attempt['slots'] = srv.slots
                attempt['argv_tail'] = srv.argv[-20:]
                idle = floors_ok()
                attempt['idle_floors'] = idle
                print(f"  boot {boot['label']}: load_s={srv.load_s} idle={idle}", flush=True)
                if not idle['passed']:
                    attempt['status'] = 'idle_floor_fail'
                    attempts.append(attempt)
                    continue

                set_gpu_state('scoring', active_arm=boot['label'], current_run_id=run_dir.name)

                def chat(**kwargs):
                    return chat_direct_effort_off(api_key, kwargs.pop('model'), **kwargs)

                suite = run_lean_suite(chat, _XL_MODEL_ALIAS)
                attempt.update(suite)
                attempt['alias'] = 'ud-q4-k-xl-256k'
                attempt['canonical'] = _XL_MODEL_ALIAS
                attempt['context'] = 262144
                attempt['source'] = 'live_direct_llama'
                attempt['engine'] = 'llama.cpp-b12977'
                attempt['weights'] = str(_XL_WEIGHTS)
                attempt['mtp'] = str(_XL_MTP) if boot['mtp_n'] else None
                attempt['status'] = 'ok' if attempt.get('passed_floors') else 'floors_fail'
                attempts.append(attempt)
                # Prefer first boot that clears floors + completes suite
                if attempt.get('passed_floors'):
                    # Shallow summaries only — never nest `attempts` inside a member of itself
                    # (json.dumps → Circular reference).
                    out = dict(attempt)
                    out['boot_attempts'] = [
                        {
                            'boot': a.get('boot'),
                            'status': a.get('status'),
                            'load_s': a.get('load_s'),
                            'idle_floors': a.get('idle_floors'),
                            'error': a.get('error'),
                            'pre_free_mib': a.get('pre_free_mib'),
                        }
                        for a in attempts
                    ]
                    return out
                # Floors failed mid-suite — try next boot
                continue
        except Exception as exc:
            last_err = repr(exc)
            attempt['status'] = 'boot_error'
            attempt['error'] = last_err
            attempts.append(attempt)
            print(f"  boot {boot['label']} error: {last_err[:500]}", flush=True)
            continue

    return {
        'alias': 'ud-q4-k-xl-256k',
        'canonical': _XL_MODEL_ALIAS,
        'context': 262144,
        'source': 'live_direct_llama',
        'status': 'failed',
        'error': last_err,
        'boot_attempts': attempts,
        'passed_floors': False,
        'floors': floors_ok(),
    }


def run_phase_c(
    router_key: str,
    direct_key: str,
    run_dir: Path,
    *,
    dry_run: bool = False,
    reuse_track_a_controls: bool = True,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        'track': 'C',
        'started_utc': utcnow(),
        'context': 262144,
        'fallback_model': FALLBACK_MODEL,
        'fallback_arm': FALLBACK_ARM,
        'reuse_track_a_controls': reuse_track_a_controls,
        'xl_weights': str(_XL_WEIGHTS),
        'xl_mtp': str(_XL_MTP),
        'llama_server': str(_LLAMA_SERVER),
        'arms': [],
        'status': 'running',
    }
    if dry_run:
        doc['status'] = 'dry-run'
        doc['planned_arms'] = [
            'qwen4-256k (strata UD-IQ4_XS control)',
            'ud-q4-k-xl-256k (llama.cpp candidate)',
            'qwen4-fallback-256k (Q4_K_M control)',
        ]
        doc['suite'] = [
            f'multi_turn_{MULTI_TURN_C}',
            f'growing_{list(GROWING_SIZES_C)}',
            f'needles_{list(NEEDLES_C)}',
            'solo_decode',
            'coding',
            'floors',
        ]
        write_receipt_atomic(RECEIPT_C, doc)
        return doc

    try:
        # 1) Strata 256k control
        strata = run_phase_c_control_router(
            router_key,
            alias='qwen4-256k',
            canonical='qwen4-strata-256k',
            run_dir=run_dir,
            reuse_track_a=reuse_track_a_controls,
        )
        doc['arms'].append(strata)
        write_receipt_atomic(RECEIPT_C, doc)

        # 2) XL candidate (direct)
        xl = run_phase_c_xl_direct(direct_key, run_dir)
        doc['arms'].append(xl)
        write_receipt_atomic(RECEIPT_C, doc)

        # 3) Q4_K_M 256k control (after XL: picker was stopped; switch restores it)
        q4km = run_phase_c_control_router(
            router_key,
            alias='qwen4-fallback-256k',
            canonical='qwen4-35b-a3b-256k',
            run_dir=run_dir,
            reuse_track_a=reuse_track_a_controls,
        )
        doc['arms'].append(q4km)
        write_receipt_atomic(RECEIPT_C, doc)

        doc['comparison'] = {
            'strata': summarize_arm(strata),
            'xl': summarize_arm(xl) if xl.get('multi_turn') else {'alias': 'ud-q4-k-xl-256k', 'status': xl.get('status'), 'error': xl.get('error')},
            'q4km': summarize_arm(q4km),
        }
        if xl.get('multi_turn'):
            doc['judgment'] = judge_xl_vs_strata(xl, strata)
        else:
            doc['judgment'] = {
                'verdict': 'REJECT keep Strata 256k',
                'accept_xl': False,
                'reasons': ['XL arm failed to complete suite', xl.get('error')],
                'seal_recommended': False,
            }
        doc['status'] = 'completed'
        doc['finished_utc'] = utcnow()
        print('\n===== TRACK C VERDICT =====', flush=True)
        print(json.dumps(doc['judgment'], indent=2), flush=True)
    except BaseException as exc:
        doc['status'] = 'error'
        doc['error'] = repr(exc)
        doc['finished_utc'] = utcnow()
        raise
    finally:
        write_receipt_atomic(RECEIPT_C, doc)
    return doc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def print_dry_run_plan(phase: str) -> None:
    print('=== DRY RUN ===')
    print(f'phase={phase}')
    if phase in ('A', 'all'):
        print('Track A presets:', [p['alias'] for p in PRESETS_A])
        print('  multi-turn turns:', MULTI_TURN_COUNT, 'secret_turns:', SECRET_TURNS)
        print('  growing sizes base:', GROWING_SIZES_BASE, '256k+:', GROWING_SIZES_256K)
        print('  max_tokens:', MAX_TOKENS_CAPS)
        print('  needles base:', NEEDLES_BASE, '256k+:', NEEDLES_256K)
    if phase in ('A2', 'all'):
        print('Track A2 ladder:', [(r['label'], r['max_context']) for r in A2_LADDER])
        print('  base arm:', A2_BASE_ARM, '+ kv-resident 16384 (+ bumps)')
        print('  binary:', opt._QWEN4_STRATA_EXE)
    if phase in ('C', 'all'):
        print('Track C arms: strata-256k control, UD-Q4_K_XL candidate, Q4_K_M control')
        print('  growing:', GROWING_SIZES_C, 'needles:', NEEDLES_C, 'multi_turn:', MULTI_TURN_C)
        print('  XL weights:', _XL_WEIGHTS)
        print('  XL MTP:', _XL_MTP)
        print('  llama-server:', _LLAMA_SERVER)
        print('  boot attempts:', [b['label'] for b in XL_BOOT_ATTEMPTS])
    print('Locks:', CAMPAIGN_LOCK, SWITCH_LOCK)
    print('Fallback:', FALLBACK_MODEL, FALLBACK_ARM)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('A', 'A2', 'C', 'all'), default='A')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument(
        '--rerun-controls',
        action='store_true',
        help='Track C: re-run Strata/Q4_K_M controls live instead of reusing Track A metrics',
    )
    args = parser.parse_args()

    os.umask(0o077)
    if args.dry_run:
        print_dry_run_plan(args.phase)
        api_key = 'dry-run'
        run_dir = HERE / f'context-retention-dry-{time.time_ns()}'
        run_dir.mkdir(mode=0o700)
        if args.phase in ('A', 'all'):
            run_phase_a(api_key, run_dir, dry_run=True)
        if args.phase in ('A2', 'all'):
            run_phase_a2(api_key, run_dir, dry_run=True)
        if args.phase in ('C', 'all'):
            run_phase_c(api_key, api_key, run_dir, dry_run=True)
        print('Dry-run receipts written.', flush=True)
        return

    api_key = pexp.load_router_api_key()
    # Direct Strata / llama trials also need the native/sglang-quality key for :8080 bearer
    direct_key = opt.load_api_key()

    run_dir = HERE / f'context-retention-{time.time_ns()}'
    run_dir.mkdir(mode=0o700)

    set_worker('context-retention', status='running', phase=args.phase, run_dir=str(run_dir), pid=os.getpid())
    restore_info: dict[str, Any] = {}
    status = 'running'

    require_shared_data_root()

    with CAMPAIGN_LOCK.open('rb') as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.phase in ('A', 'all'):
                print('\n######## TRACK A ########', flush=True)
                run_phase_a(api_key, run_dir, dry_run=False)

            if args.phase in ('A2', 'all'):
                print('\n######## TRACK A2 ########', flush=True)
                run_phase_a2(direct_key, run_dir, dry_run=False)

            if args.phase in ('C', 'all'):
                print('\n######## TRACK C ########', flush=True)
                run_phase_c(
                    api_key,
                    direct_key,
                    run_dir,
                    dry_run=False,
                    reuse_track_a_controls=not args.rerun_controls,
                )

            status = 'completed'
        except BaseException as exc:
            status = 'error'
            print(f'CAMPAIGN ERROR: {exc!r}', flush=True)
            raise
        finally:
            print(f'\nRestoring fallback {FALLBACK_MODEL} ({FALLBACK_ARM}) ...', flush=True)
            set_gpu_state('switching', active_arm=FALLBACK_ARM, current_run_id='restore')
            try:
                # Ensure any direct server is gone before switch-engine
                try:
                    opt.stop_picker_local(timeout_s=30.0)
                except Exception:
                    pass
                # Kill leftover llama-server if any
                for pid in opt.read_gpu_compute_pids():
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
                time.sleep(1.0)
                restore_s = restore_fallback(run_dir)
                active = subprocess.check_output(
                    ['systemctl', '--user', 'is-active', 'picker-local.service'], text=True,
                ).strip()
                idle_p = subprocess.run(
                    [sys.executable, '-B', str(opt.APP / 'scripts/picker-local.py'), 'idle', FALLBACK_MODEL],
                    capture_output=True, text=True, timeout=30,
                )
                vfree_end, vused_end = pexp.read_gpu_mem()
                hmem_end = pexp.read_host_mem()
                restore_info = {
                    'model': FALLBACK_MODEL,
                    'arm': FALLBACK_ARM,
                    'restore_s': restore_s,
                    'service_active': active,
                    'idle_rc': idle_p.returncode,
                    'vram_free_mib': vfree_end,
                    'vram_used_mib': vused_end,
                    **hmem_end,
                    'passed': (active == 'active' and idle_p.returncode == 0 and vfree_end >= 2500),
                }
            except Exception as rexc:
                restore_info = {'error': repr(rexc), 'passed': False}
            print('RESTORE_CHECK:', json.dumps(restore_info), flush=True)
            set_gpu_state('idle' if restore_info.get('passed') else 'error', active_arm=FALLBACK_ARM)
            set_worker('context-retention', status=status, restore=restore_info)

            for path in (RECEIPT_A, RECEIPT_A2, RECEIPT_C):
                if path.is_file():
                    try:
                        doc = json.loads(path.read_text(encoding='utf-8'))
                        doc['restore_check'] = restore_info
                        write_receipt_atomic(path, doc)
                    except Exception:
                        pass

    if status != 'completed' or not restore_info.get('passed'):
        sys.exit(1)


if __name__ == '__main__':
    main()
