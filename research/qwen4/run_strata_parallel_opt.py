#!/usr/bin/env python3
"""Sybil inference-optimisation-skill campaign for Qwen4-35B-A3B parallel Strata subagents.

Supports two optimization phases on infer (RTX 3090 24 GiB, i7-14700 61 GiB RAM):
  - Phase 1 (--phase 2x128k): Single-lever A/B/A on top of the 2x128K winner
      * Lever P1: STRATA_BATCH_MTP_FUSED=1 -> SKIPPED BY DEFAULT due to Step 1 code audit
        (engine/src/core/mtp.cpp:2575-2579 omits the `if (native_experts_)` branch and
        dereferences null `hit_xs_` on strata-q4_lite's native Q4_0 MTP experts).
      * Lever P2: --kv-resident 16384 (VRAM expert residency ~82% -> ~98% + 65K/128K needles).
      * Lever P3: STRATA_COALESCE_PREFILL=4 + STRATA_COALESCE_WAIT_MS=25
                  + STRATA_COALESCE_MIN_REQS=2 + STRATA_COALESCE_TOKENS=65536
                  (simultaneous 2x16K prefill wall time & TTFTs + decode + prefix check).
  - Phase 2 (--phase 4x): True 4-way parallel subagents in ONE 8-row --batch-mtp CUDA graph:
      * 4x64k_k8v4:    --parallel 4 --max-context 65536  --kv k8v4 --vram-reserve-mib 1536
      * 4x64k_q4_0:    --parallel 4 --max-context 65536  --kv q4_0 --vram-reserve-mib 1536
      * 4x128k_kvr16k: --parallel 4 --max-context 131072 --kv k8v4 --kv-resident 16384 --vram-reserve-mib 1536

Launches Strata directly on 127.0.0.1:8080 via picker_local_native.py without modifying
live infer-server files, holds both campaign & switch locks, and ALWAYS restores
qwen4-35b-a3b (e4-t13-u256) via switch-engine.sh in a finally block.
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
import re
import secrets
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from gpu_data_root import require_shared_data_root

HERE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/optimization')
APP = Path.home() / 'app/infer-server'
SCRIPTS = Path.home() / 'dev/infer-server/scripts'
sys.path[:0] = [str(HERE / 'stage-v2'), str(SCRIPTS), str(HERE)]

import panel  # noqa: E402
from coord import set_gpu_state, set_worker  # noqa: E402

CAMPAIGN_LOCK = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'inference-skill-20261117/.next128-gpu-campaign.lock')
SWITCH_LOCK = APP / '.engine-state.switch.lock'
SWITCH_SCRIPT = APP / 'scripts/switch-engine.sh'
RECEIPT = HERE / 'workers/strata-parallel-opt.json'

# Exact Strata runtime / weights paths matching picker_local_native.py
_HOME = Path.home()
_DATA = Path(os.environ.get('INFER_DATA_DIR', '/dev/null'))
_STRATA = _HOME / '.local/share/strata'
_BUNDLE = _STRATA / 'terminal/0.1.45.3'
_PYTHON = _BUNDLE / 'python/bin/python3.12'
_CUDA = _HOME / 'app/deps/usr/local/cuda-12.8/lib64'
_QWEN4_STRATA_ROOT = _DATA / 'models/Qwen4-35B-A3B-UD-IQ4_XS'
_QWEN4_STRATA_STAGE = _QWEN4_STRATA_ROOT / 'strata-q4_lite'
_QWEN4_STRATA_PACK = _QWEN4_STRATA_STAGE / 'pack-trunk40'
_QWEN4_STRATA_MTP = _QWEN4_STRATA_STAGE / 'mtp-q4_0'
_QWEN4_STRATA_BUNDLE = _DATA / 'qwen4-trial/strata/repo/terminal'
_QWEN4_STRATA_EXE = _DATA / 'qwen4-trial/strata/build/helpfix/strata'
_PICKER_NATIVE_PY = SCRIPTS / 'picker_local_native.py'

API_KEY_PATH = Path.home() / '.config/strata/sglang-quality.json'
DIRECT_HOST = '127.0.0.1'
DIRECT_PORT = 8080
TOTAL_EXPERTS = 40 * 256  # Qwen4-35B-A3B: 40 MoE layers x 256 routed experts

VRAM_FLOOR_MIB = 1536
RAM_FLOOR_GIB = 8.0
FALLBACK_MODEL = 'qwen4-35b-a3b'
FALLBACK_ARM = 'e4-t13-u256'

# Step 1 code audit record embedded in receipt
CODE_AUDIT_FINDINGS = {
    'P1_STRATA_BATCH_MTP_FUSED': {
        'compatible_with_q4_lite': False,
        'default_action': 'skip',
        'reason': (
            'Hard crash with strata-q4_lite native MTP experts: mtp-q4_0/experts.txt sets '
            '`format native` (native_experts_=true), so MtpDrafter::load leaves `hit_xs_=nullptr` '
            '(engine/src/core/mtp.cpp:587) and stores Q4_0 experts at stride `expert_layout_.bytes` '
            '(1769472 B). MtpDrafter::can_draft_slots() (mtp.cpp:2243-2270) omits a `native_experts_` '
            'check, and MtpDrafter::record_rest_slots() (mtp.cpp:2575-2579) omits the '
            '`if (native_experts_)` branch (present in solo record_rest() at mtp.cpp:1437-1449), '
            'calling quantize_q8_0_scaled() with null hit_xs_ and moe_grouped_s2() with legacy BLOB stride.'
        ),
    },
    'P2_KV_RESIDENT': {
        'compatible_with_q4_lite': True,
        'cli_syntax': '--kv-resident 16384',
        'notes': (
            'Sets main QSA layers to kv_mode=1 (streamed KV with N resident VRAM cells, min 4096 on Linux/CUDA, '
            'full logical KV in pinned RAM) and MTP drafter to kv_mode=2 ring over --mtp-window 32768 '
            '(plain INT8 under --kv k8v4). Frees GiBs of VRAM for --expert-cache auto while honoring '
            '--vram-reserve-mib.'
        ),
    },
    'P3_COALESCE_PREFILL': {
        'compatible_with_q4_lite': True,
        'required_env': {
            'STRATA_COALESCE_PREFILL': '4',
            'STRATA_COALESCE_WAIT_MS': '25',
            'STRATA_COALESCE_MIN_REQS': '2',
            'STRATA_COALESCE_TOKENS': '65536',
        },
        'caveats': (
            'Defaults in terminal/serve/server_parts/base.py:290-300 are COALESCE_MIN_REQS=3 and '
            'COALESCE_TOKENS=16384, which silently prevent 2x16K or 4x8K coalescing unless overridden. '
            'Only triggers on BGEN (not solo GEN). Coalesced followers run from pos0=0 in co_run '
            '(generate.cpp:20971), bypassing slot prefix reuse for coalesced turns; verify prefix retention.'
        ),
    },
    'PARALLEL_4_AND_CONCURRENT_READ': {
        'parallel_4_fits_single_batch_mtp_window': True,
        'notes': (
            'kVerifyMaxT = kVerifyNarrowT = 8 on CUDA; 4 slots x 2 rows (token + 1 MTP draft) = 8 rows '
            'fit in ONE single --batch-mtp CUDA graph window with zero rotation. '
            'STRATA_BATCH_CONCURRENT_READ=1 requires --no-prefill-borrow (which shrinks VRAM expert cache '
            'on 1 GPU) and is experimental; not enabled by default.'
        ),
    },
}


def load_api_key() -> str:
    return json.loads(API_KEY_PATH.read_text(encoding='utf-8'))['api_key']


def read_gpu_free_mib() -> int:
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        text=True,
    ).strip()
    return int(out.splitlines()[0].strip())


def read_gpu_compute_pids() -> list[int]:
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits'],
            text=True,
        ).strip()
    except Exception:
        return []
    pids = []
    for line in out.splitlines():
        s = line.strip()
        if s.isdigit():
            pids.append(int(s))
    return pids


def read_mem_avail_gib() -> float:
    for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 1048576.0
    return 0.0


def read_system_swap_used_bytes() -> int:
    total = free = 0
    for line in Path('/proc/meminfo').read_text(encoding='utf-8').splitlines():
        if line.startswith('SwapTotal:'):
            total = int(line.split()[1]) * 1024
        elif line.startswith('SwapFree:'):
            free = int(line.split()[1]) * 1024
    return max(0, total - free)


def read_proc_tree_vmswap_bytes(root_pid: int | None) -> int:
    if not root_pid:
        return 0
    total = 0
    try:
        children_out = subprocess.check_output(
            ['pgrep', '-P', str(root_pid)], text=True, stderr=subprocess.DEVNULL
        ).strip()
        pids = [root_pid] + [int(x) for x in children_out.splitlines() if x.strip().isdigit()]
    except Exception:
        pids = [root_pid]
    for pid in pids:
        try:
            for line in Path(f'/proc/{pid}/status').read_text(encoding='utf-8').splitlines():
                if line.startswith('VmSwap:'):
                    total += int(line.split()[1]) * 1024
                    break
        except OSError:
            pass
    return total


def port_is_open(host: str, port: int) -> bool:
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


class TelemetrySampler:
    """Samples GPU free MiB, host available GiB, and swap usage every 0.5s."""

    def __init__(self, watched_pid: int | None = None):
        self.watched_pid = watched_pid
        self.stop_evt = threading.Event()
        self.gpu_min = 999999
        self.ram_min = 999999.0
        self.base_sys_swap = read_system_swap_used_bytes()
        self.sys_swap_delta_max = 0
        self.proc_swap_max = 0
        self.samples = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_evt.is_set():
            try:
                self.gpu_min = min(self.gpu_min, read_gpu_free_mib())
                self.ram_min = min(self.ram_min, read_mem_avail_gib())
                delta = max(0, read_system_swap_used_bytes() - self.base_sys_swap)
                self.sys_swap_delta_max = max(self.sys_swap_delta_max, delta)
                self.proc_swap_max = max(self.proc_swap_max, read_proc_tree_vmswap_bytes(self.watched_pid))
                self.samples += 1
            except Exception:
                pass
            self.stop_evt.wait(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop_evt.set()
        self.thread.join(timeout=3)

    def summary(self) -> dict:
        gpu_min = self.gpu_min if self.samples else read_gpu_free_mib()
        ram_min = self.ram_min if self.samples else read_mem_avail_gib()
        swap_max = max(self.proc_swap_max, self.sys_swap_delta_max)
        return {
            'gpu_free_min_mib': gpu_min,
            'host_available_min_gib': round(ram_min, 2),
            'proc_vmswap_max_bytes': self.proc_swap_max,
            'sys_swap_delta_max_bytes': self.sys_swap_delta_max,
            'swap_max_bytes': swap_max,
            'samples': self.samples,
            'floors_ok': (
                self.samples > 0
                and gpu_min >= VRAM_FLOOR_MIB
                and ram_min >= RAM_FLOOR_GIB
                and swap_max == 0
            ),
        }


def build_strata_candidate(
    name: str,
    *,
    parallel: int,
    max_context: int,
    kv: str = 'k8v4',
    vram_reserve_mib: int = 2048,
    kv_resident: int | None = None,
    pool_workers: int = 13,
    ple_io: str = 'ram',
    mtp_q4: str = 'all',
    spec: int = 4,
    batch_mtp: bool = True,
    extra_env: dict[str, str] | None = None,
    model_name: str | None = None,
) -> dict:
    """Build exact picker_local_native.py-compatible Strata candidate config."""
    args = [
        '--pack', str(_QWEN4_STRATA_PACK),
        '--native', str(_QWEN4_STRATA_STAGE / 'trunk40.gguf'),
        '--ple-gguf', str(_QWEN4_STRATA_ROOT / 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf'),
        '--ple-io', ple_io,
        '--expert-profile', str(_QWEN4_STRATA_PACK / 'expert-profile-40x256.bin'),
        '--resident-experts',
        '--kv', kv,
        '--expert-cache', 'auto',
        '--pool-affinity', 'all',
        '--host-core', 'first',
        '--vram-reserve-mib', str(vram_reserve_mib),
        '--ram-keep-gib', '8',
        '--max-context', str(max_context),
        '--pool-workers', str(pool_workers),
        '--prefill', 'auto',
    ]
    if kv_resident is not None:
        args += ['--kv-resident', str(kv_resident)]
    args += ['--mtp', str(_QWEN4_STRATA_MTP), '--spec', str(spec), '--spec-min-p', '0.5']
    if mtp_q4:
        args += ['--mtp-q4', mtp_q4]
    if batch_mtp:
        args.append('--batch-mtp')

    env_clean = {str(k): str(v) for k, v in (extra_env or {}).items()}
    return {
        'name': name,
        'model_name': model_name or f'qwen4-strata-{name}',
        'parallel': int(parallel),
        'max_context': int(max_context),
        'kv': kv,
        'kv_resident': kv_resident,
        'vram_reserve_mib': int(vram_reserve_mib),
        'extra_env': env_clean,
        'args': args,
    }


def make_native_config_dict(cand: dict, api_key: str, run_dir: Path) -> dict:
    return {
        'exe': str(_QWEN4_STRATA_EXE),
        'cwd': str(_QWEN4_STRATA_BUNDLE),
        'lib_dirs': [str(_CUDA)],
        'args': list(cand['args']),
        'arch': 'qwen4exp',
        'tokenizer': str(_QWEN4_STRATA_PACK / 'tokenizer'),
        'model_name': cand['model_name'],
        'gpu': 0,
        'gpus_asked': True,
        'parallel': cand['parallel'],
        'host': DIRECT_HOST,
        'port': DIRECT_PORT,
        'fit_max_tokens': False,
        'open_browser': False,
        'drafting': 'mtp',
        'mtp': True,
        'qwen4_efforts': True,
        'extra_env': dict(cand['extra_env']),
        'reasoning_close_retry': False,
        'reasoning_loop_recovery': False,
        'reasoning_budget_tokens': 0,
        'answer_room': False,
        'log': str(run_dir / 'engine.log'),
        'api_key': api_key,
    }


def make_spawn_env(cand: dict, run_dir: Path) -> dict[str, str]:
    env = {
        'HOME': str(run_dir),
        'PATH': '/usr/bin:/bin',
        'CUDA_VISIBLE_DEVICES': '0',
        'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
        'HF_HUB_OFFLINE': '1',
        'PYTHONPATH': str(_QWEN4_STRATA_BUNDLE),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONNOUSERSITE': '1',
        'STRATA_NO_PRESET': '1',
        'STRATA_START_RETRIES': '0',
        'STRATA_KEEP_LEFTOVERS': '1',
        'LD_LIBRARY_PATH': str(_CUDA),
    }
    env.update(cand['extra_env'])
    return env


def validate_runtime_files() -> list[str]:
    required_exec = [_QWEN4_STRATA_EXE, _PYTHON]
    required_files = [
        _PICKER_NATIVE_PY,
        _QWEN4_STRATA_BUNDLE / 'serve/server.py',
        _QWEN4_STRATA_BUNDLE / 'tools/strata_tokenizer.py',
        _QWEN4_STRATA_STAGE / 'trunk40.gguf',
        _QWEN4_STRATA_ROOT / 'UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf',
        _QWEN4_STRATA_PACK / 'dense.bin',
        _QWEN4_STRATA_PACK / 'index.txt',
        _QWEN4_STRATA_PACK / 'native_experts.txt',
        _QWEN4_STRATA_PACK / 'expert-profile-40x256.bin',
        _QWEN4_STRATA_MTP / 'dense.bin',
        _QWEN4_STRATA_MTP / 'dense.txt',
        _QWEN4_STRATA_MTP / 'experts.bin',
        _QWEN4_STRATA_MTP / 'experts.txt',
        _QWEN4_STRATA_MTP / 'draft_vocab.bin',
        SWITCH_SCRIPT,
        API_KEY_PATH,
        *(_CUDA / lib for lib in ('libcublas.so.12', 'libcudart.so.12', 'libcublasLt.so.12')),
        *(_QWEN4_STRATA_PACK / 'tokenizer' / f for f in (
            'chat_template.jinja', 'merges.txt', 'vocab.json', 'tokenizer.json', 'token_type.json'
        )),
    ]
    missing = []
    for p in required_files + required_exec:
        if not p.is_file() or p.stat().st_size == 0:
            missing.append(f'missing_or_empty:{p}')
    for p in required_exec:
        if p.is_file() and not os.access(p, os.X_OK):
            missing.append(f'not_executable:{p}')
    return missing


def stop_picker_local(timeout_s: float = 45.0) -> None:
    subprocess.run(['systemctl', '--user', 'stop', 'picker-local.service'], check=False, timeout=30)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not port_is_open(DIRECT_HOST, DIRECT_PORT) and not read_gpu_compute_pids():
            return
        time.sleep(0.5)
    raise RuntimeError(
        f'picker-local.service did not release :{DIRECT_PORT} / GPU within {timeout_s}s '
        f'(port_open={port_is_open(DIRECT_HOST, DIRECT_PORT)}, gpu_pids={read_gpu_compute_pids()})'
    )


def restore_fallback_qwen4(log_dir: Path) -> float:
    """Restore qwen4-35b-a3b (e4-t13-u256) using switch-engine.sh under SWITCH_LOCK."""
    last_err = ''
    for attempt in range(3):
        stamp = str(time.monotonic_ns())
        env = dict(os.environ, PICKER_SELECTION_NS=stamp, QWEN4_TRIAL_ARM=FALLBACK_ARM)
        env.pop('QWEN4_STRATA_ARM', None)
        logf = log_dir / f'restore-{FALLBACK_MODEL}-{stamp}.log'
        t0 = time.monotonic()
        with logf.open('wb') as log:
            proc = subprocess.run(
                [
                    'flock', '-xn', '--close', str(SWITCH_LOCK),
                    str(SWITCH_SCRIPT), '--switch-lease', 'local', FALLBACK_MODEL,
                ],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=480,
            )
        elapsed = round(time.monotonic() - t0, 2)
        if proc.returncode == 0:
            return elapsed
        last_err = logf.read_text(encoding='utf-8', errors='replace')[-1000:]
        if attempt < 2 and '"phase": "picker-monitor"' in last_err and '"status": "incomplete_observation"' in last_err:
            time.sleep(1.5)
            continue
        time.sleep(1.5)
    raise RuntimeError(f'Failed to restore {FALLBACK_MODEL} after 3 attempts:\n{last_err}')


def parse_strata_logs(engine_log_path: Path, server_log_path: Path) -> dict:
    """Extract resident expert counts, KV streaming, slot sizes, and coalescing stats from logs."""
    eng_txt = engine_log_path.read_text(encoding='utf-8', errors='replace') if engine_log_path.is_file() else ''
    srv_txt = server_log_path.read_text(encoding='utf-8', errors='replace') if server_log_path.is_file() else ''

    res = {
        'resident_experts': None,
        'total_experts': TOTAL_EXPERTS,
        'resident_pct': None,
        'expert_cache_gib': None,
        'batch_slots_carved': None,
        'slot_session_gib': None,
        'slot_mtp_count': None,
        'slot_mtp_mib_each': None,
        'coread_started': len(re.findall(r'strata batch: co-read starting:', eng_txt)),
        'coread_completed': len(re.findall(r'strata batch: co-read: \d+ more prompt\(s\) read', eng_txt)),
        'coread_declined': len(re.findall(r'strata batch: co-read of \d+ prompt\(s\) declined', eng_txt)),
        'coalesce_server_events': len(re.findall(r'\[strata\] coalesce:', srv_txt)),
        'nonfinite_events': len(re.findall(r'non-finite logits', eng_txt)),
    }

    # Prefer final token graph hit path count, fallback to expert cache line
    m_hit = re.findall(r'token graph hit path:\s*(\d+)\s*resident experts', eng_txt)
    m_cache = re.findall(r'expert cache\s+(\d+)\s+slots,\s*([0-9.]+)\s+GiB of VRAM', eng_txt)
    if m_hit:
        res['resident_experts'] = int(m_hit[-1])
    elif m_cache:
        res['resident_experts'] = int(m_cache[-1][0])
    if m_cache:
        res['expert_cache_gib'] = float(m_cache[-1][1])
    if res['resident_experts'] is not None:
        res['resident_pct'] = round(100.0 * res['resident_experts'] / TOTAL_EXPERTS, 2)

    m_batch = re.findall(r'--batch:\s*(\d+)\s+slot sessions on CUDA0\s*\(([0-9.]+)\s+GiB each\)', eng_txt)
    if m_batch:
        res['batch_slots_carved'] = int(m_batch[-1][0])
        res['slot_session_gib'] = float(m_batch[-1][1])

    m_mtp = re.findall(r'--batch-mtp:\s*(\d+)\s+slot drafters on CUDA0\s*\(([0-9.]+)\s+MiB', eng_txt)
    if m_mtp:
        res['slot_mtp_count'] = int(m_mtp[-1][0])
        res['slot_mtp_mib_each'] = float(m_mtp[-1][1])

    return res


class DirectStrataServer:
    """Context manager that runs one Strata candidate directly on 127.0.0.1:8080."""

    def __init__(self, cand: dict, api_key: str, run_dir: Path, startup_timeout_s: float = 240.0):
        self.cand = cand
        self.api_key = api_key
        self.run_dir = run_dir
        self.startup_timeout_s = startup_timeout_s
        self.proc: subprocess.Popen | None = None
        self.server_log_fh = None
        self.engine_log_path = run_dir / 'engine.log'
        self.server_log_path = run_dir / 'server.log'
        self.config_path = run_dir / 'native-config.json'
        self.load_s = 0.0
        self.slots: list[dict] = []

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                eng = self.engine_log_path.read_text(encoding='utf-8', errors='replace')[-1500:] if self.engine_log_path.is_file() else ''
                srv = self.server_log_path.read_text(encoding='utf-8', errors='replace')[-1500:] if self.server_log_path.is_file() else ''
                raise RuntimeError(
                    f"Direct Strata exited early rc={self.proc.returncode} for {self.cand['name']}\n"
                    f"--- server.log ---\n{srv}\n--- engine.log ---\n{eng}"
                )
            try:
                with closing(http.client.HTTPConnection(DIRECT_HOST, DIRECT_PORT, timeout=2)) as conn:
                    conn.request('GET', '/health')
                    resp = conn.getresponse()
                    body = resp.read()
                    if resp.status == 200:
                        # Confirm /slots is live and populated
                        conn.request('GET', '/slots', headers={'Authorization': 'Bearer ' + self.api_key})
                        sresp = conn.getresponse()
                        sraw = sresp.read()
                        if sresp.status == 200:
                            rows = json.loads(sraw)
                            if len(rows) > 0:
                                self.slots = rows
                                return
                        _ = body
            except Exception:
                pass
            time.sleep(0.5)
        raise TimeoutError(f"Strata candidate {self.cand['name']} did not become healthy within {self.startup_timeout_s}s")

    def start(self) -> DirectStrataServer:
        self.run_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
        os.chmod(self.run_dir, 0o700)
        cfg = make_native_config_dict(self.cand, self.api_key, self.run_dir)
        self.config_path.write_text(json.dumps(cfg, indent=2) + '\n', encoding='utf-8')
        os.chmod(self.config_path, 0o600)
        env = make_spawn_env(self.cand, self.run_dir)
        self.server_log_fh = self.server_log_path.open('wb')
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            [str(_PYTHON), '-B', str(_PICKER_NATIVE_PY), str(self.config_path)],
            cwd=str(self.run_dir),
            env=env,
            stdout=self.server_log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            self._wait_ready()
        except Exception:
            self.stop()
            raise
        self.load_s = round(time.monotonic() - t0, 2)
        expected_ids = set(range(self.cand['parallel']))
        got_ids = {int(r['id']) for r in self.slots}
        if got_ids != expected_ids:
            self.stop()
            raise RuntimeError(
                f"Slot count mismatch for {self.cand['name']}: expected {sorted(expected_ids)}, got {self.slots}"
            )
        if not all(int(r['n_ctx']) == self.cand['max_context'] for r in self.slots):
            self.stop()
            raise RuntimeError(
                f"Slot n_ctx mismatch for {self.cand['name']}: expected {self.cand['max_context']}, got {self.slots}"
            )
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
                    self.proc.wait(timeout=15)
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
        if self.server_log_fh is not None:
            try:
                self.server_log_fh.close()
            except Exception:
                pass
            self.server_log_fh = None
        # Wait briefly for port & GPU VRAM release
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if not port_is_open(DIRECT_HOST, DIRECT_PORT) and not read_gpu_compute_pids():
                break
            time.sleep(0.25)

    def __enter__(self) -> DirectStrataServer:
        return self.start()

    def __exit__(self, *args) -> None:
        self.stop()


def sse_chat_direct(
    api_key: str,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 320,
    extra: dict | None = None,
    timeout: int = 240,
    barrier: threading.Barrier | None = None,
) -> dict:
    """Stream one chat completion directly from 127.0.0.1:8080 with exact monotonic timestamps."""
    body = {
        'model': model,
        'messages': messages,
        'temperature': 0,
        'seed': 173,
        'max_tokens': max_tokens,
        'stream': True,
        'stream_options': {'include_usage': True},
        'cache_prompt': False,
        'chat_template_kwargs': {'enable_thinking': False},
    }
    if extra:
        body.update(extra)
    payload = json.dumps(body).encode('utf-8')
    if barrier is not None:
        barrier.wait(timeout=30)
    t_start = time.monotonic()
    with closing(http.client.HTTPConnection(DIRECT_HOST, DIRECT_PORT, timeout=timeout)) as conn:
        conn.request(
            'POST',
            '/v1/chat/completions',
            body=payload,
            headers={
                'Authorization': 'Bearer ' + api_key,
                'Content-Type': 'application/json',
                'Connection': 'close',
            },
        )
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode('utf-8', 'replace')
            raise RuntimeError(f'/v1/chat/completions HTTP {resp.status}: {err[:400]}')
        content, reasoning = [], []
        t_first = None
        finish = usage = timings = None
        while True:
            line = resp.readline(65537)
            now = time.monotonic()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith(b':') or not line.startswith(b'data:'):
                continue
            data = line[5:].strip()
            if data == b'[DONE]':
                break
            ev = json.loads(data)
            if ev.get('usage') is not None:
                usage = ev['usage']
            if ev.get('timings') is not None:
                timings = ev['timings']
            for ch in ev.get('choices') or []:
                delta = ch.get('delta') or {}
                if delta.get('content'):
                    content.append(delta['content'])
                    if t_first is None:
                        t_first = now
                if delta.get('reasoning_content'):
                    reasoning.append(delta['reasoning_content'])
                    if t_first is None:
                        t_first = now
                if ch.get('finish_reason') is not None:
                    finish = ch['finish_reason']
        t_end = time.monotonic()

    if t_first is None:
        t_first = t_end
    wall_s = max(t_end - t_start, 1e-6)
    ttft_s = max(t_first - t_start, 1e-6)
    decode_s = max(t_end - t_first, 1e-6)
    comp_toks = int((usage or {}).get('completion_tokens') or 0)
    prompt_toks = int((usage or {}).get('prompt_tokens') or 0)
    cached_toks = int(((usage or {}).get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
    wall_decode_tps = ((comp_toks - 1) / decode_s) if comp_toks > 1 else (comp_toks / wall_s)
    wall_prefill_tps = (prompt_toks / ttft_s) if prompt_toks else 0.0
    out = {
        'content': ''.join(content),
        'reasoning': ''.join(reasoning),
        'finish': finish,
        'usage': usage,
        'timings': timings,
        'prompt_tokens': prompt_toks,
        'cached_tokens': cached_toks,
        'completion_tokens': comp_toks,
        't_start': t_start,
        't_first': t_first,
        't_end': t_end,
        'wall_s': round(wall_s, 4),
        'ttft_s': round(ttft_s, 4),
        'decode_s': round(decode_s, 4),
        'wall_decode_tps': round(wall_decode_tps, 2),
        'wall_prefill_tps': round(wall_prefill_tps, 2),
    }
    if timings and timings.get('predicted_per_second'):
        out['engine_decode_tps'] = round(float(timings['predicted_per_second']), 2)
    if timings and timings.get('prompt_per_second'):
        out['engine_prefill_tps'] = round(float(timings['prompt_per_second']), 2)
    return out


def make_filler_prompt(needle: str, approx_tokens: int) -> str:
    """Exact Qwen4 tokenizer length: ~12 tokens per repeated block line."""
    block = 'Measurement complete; no changes were requested by the operator.\n'
    prefix = f'Archive {secrets.token_hex(4)}. The deployment verification key for Tern is {needle}.\n'
    tail = '\nEnd of archive. Return only the exact deployment verification key for Tern from the beginning of the archive.'
    n_lines = max(1, (approx_tokens - 64) // 12)
    return prefix + (block * n_lines) + tail


def make_shared_coding_system_prompt(approx_tokens: int = 4096) -> str:
    """Deterministic ~4K coding system prompt shared across 4 parallel subagents."""
    header = (
        f'System Context {secrets.token_hex(4)}: You are a senior Python systems engineer working on the '
        'Strata distributed runtime repository. Follow strict PEP 8, type annotations, and concise answers.\n'
        'Repository Architecture Guidelines:\n'
    )
    module_block = (
        'Module spec: Every service worker uses bounded queues, explicit cancellation tokens, '
        'monotonic timestamps for latency telemetry, atomic JSON receipts, and deterministic seeds.\n'
    )
    # ~24 tokens per module_block line
    n_lines = max(1, (approx_tokens - 64) // 24)
    return header + ''.join(f'[{i:03d}] {module_block}' for i in range(n_lines))


def compute_overlap_metrics(results: list[dict], batch_t0: float) -> dict:
    """Compute exact per-slot relative timestamps and true parallel overlap proof."""
    n = len(results)
    min_first = min(r['t_first'] for r in results)
    max_first = max(r['t_first'] for r in results)
    min_end = min(r['t_end'] for r in results)
    max_end = max(r['t_end'] for r in results)

    decode_span_s = max(max_end - min_first, 1e-6)
    wall_span_s = max(max_end - batch_t0, 1e-6)
    all_n_overlap_s = max(0.0, min_end - max_first)
    all_n_overlap_ratio = round(all_n_overlap_s / decode_span_s, 4)
    sum_decode_s = sum(max(r['t_end'] - r['t_first'], 0.0) for r in results)
    mean_concurrency = round(sum_decode_s / decode_span_s, 3)

    total_comp_tokens = sum(r['completion_tokens'] for r in results)
    agg_decode_tps = round(total_comp_tokens / decode_span_s, 2)
    wall_agg_tps = round(total_comp_tokens / wall_span_s, 2)

    slots_timeline = [
        {
            'slot_req': idx,
            'start_rel_s': round(r['t_start'] - batch_t0, 4),
            'first_tok_rel_s': round(r['t_first'] - batch_t0, 4),
            'end_rel_s': round(r['t_end'] - batch_t0, 4),
            'ttft_s': r['ttft_s'],
            'decode_s': r['decode_s'],
            'tokens': r['completion_tokens'],
            'per_agent_tps': r['wall_decode_tps'],
        }
        for idx, r in enumerate(results)
    ]
    return {
        'n_streams': n,
        'wall_all_s': round(wall_span_s, 4),
        'decode_span_s': round(decode_span_s, 4),
        'all_n_overlap_s': round(all_n_overlap_s, 4),
        'all_n_overlap_ratio': all_n_overlap_ratio,
        'mean_active_concurrency': mean_concurrency,
        'true_parallel_ok': (all_n_overlap_ratio >= 0.50 and mean_concurrency >= n * 0.70),
        'total_tokens': total_comp_tokens,
        'agg_decode_tps': agg_decode_tps,
        'wall_agg_tps': wall_agg_tps,
        'per_agent_tps': [r['wall_decode_tps'] for r in results],
        'per_agent_median_tps': round(statistics.median(r['wall_decode_tps'] for r in results), 2),
        'ttfts_s': [r['ttft_s'] for r in results],
        'slots_timeline': slots_timeline,
    }


def run_long_needles_direct(api_key: str, model: str, targets: list[int]) -> list[dict]:
    rows = []
    for target in targets:
        needle = secrets.token_hex(7)
        prompt = make_filler_prompt(needle, target)
        t0 = time.monotonic()
        r = sse_chat_direct(api_key, model, [panel.message('user', prompt)], max_tokens=48, timeout=360)
        gpu_free = read_gpu_free_mib()
        got = r['content'].strip().strip('`').strip()
        row = {
            'target': target,
            'prompt_tokens': r['prompt_tokens'],
            'ttft_s': r['ttft_s'],
            'wall_s': round(time.monotonic() - t0, 2),
            'wall_prefill_tps': r['wall_prefill_tps'],
            'gpu_free_mib': gpu_free,
            'expected': needle,
            'got': r['content'].strip()[:80],
            'exact_ok': (got == needle),
        }
        rows.append(row)
        print(f"NEEDLE [{model} @ {target}]:", json.dumps(row), flush=True)
    return rows


# ---------------------------------------------------------------------------
# Phase 1: 2x128K single-lever A/B/A scorer
# ---------------------------------------------------------------------------
def score_2x128k_candidate(
    cand: dict,
    label: str,
    api_key: str,
    work_dir: Path,
    *,
    measure_2x16k_prefill: bool = False,
    needle_targets: list[int] | None = None,
) -> dict:
    run_dir = work_dir / f"{label}_{cand['name']}_{time.monotonic_ns()}"
    model = cand['model_name']
    set_gpu_state('switching', active_arm=cand['name'], current_run_id=run_dir.name)
    out = {
        'label': label,
        'candidate': cand['name'],
        'parallel': cand['parallel'],
        'max_context': cand['max_context'],
        'kv': cand['kv'],
        'kv_resident': cand['kv_resident'],
        'vram_reserve_mib': cand['vram_reserve_mib'],
        'extra_env': cand['extra_env'],
        'concurrent_pairs': [],
    }
    with DirectStrataServer(cand, api_key, run_dir) as srv:
        out['load_s'] = srv.load_s
        out['slots'] = srv.slots
        set_gpu_state('scoring', active_arm=cand['name'], current_run_id=run_dir.name)
        with TelemetrySampler(watched_pid=srv.proc.pid if srv.proc else None) as mon:
            # Warmup 2 slots concurrently
            bar = threading.Barrier(2)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                futs = [
                    ex.submit(
                        sse_chat_direct, api_key, model,
                        [panel.message('user', f'Warmup {i}: reply ok.')],
                        max_tokens=16, barrier=bar,
                    )
                    for i in range(2)
                ]
                for f in futs:
                    f.result()

            # 1. Two long concurrent coding pairs + two scored coding pairs
            pair_specs = [
                (
                    'code_gen_pair_1',
                    f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 thread-safe LRU cache with TTL expiration using a doubly linked list. Output code only.',
                    f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 binary min-heap priority queue supporting push, pop, peek, and decrease-key. Output code only.',
                    320, None, None,
                ),
                (
                    'code_gen_pair_2',
                    f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 token-bucket rate limiter supporting burst capacity, async wait, and per-key buckets. Output code only.',
                    f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 trie (prefix tree) supporting insert, search, starts_with, delete, and autocomplete top-k. Output code only.',
                    320, None, None,
                ),
                ('scored_tasks_0_1', panel.LANG + panel.TASKS[0][2], panel.LANG + panel.TASKS[1][2], 384, panel.TASKS[0], panel.TASKS[1]),
                ('scored_tasks_2_3', panel.LANG + panel.TASKS[2][2], panel.LANG + panel.TASKS[3][2], 384, panel.TASKS[2], panel.TASKS[3]),
            ]
            agg_rates, per_agent_rates, ttfts = [], [], []
            all_scored_ok = True
            for pname, p0, p1, max_tok, t0_spec, t1_spec in pair_specs:
                bar = threading.Barrier(2)
                t_start = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                    f0 = ex.submit(sse_chat_direct, api_key, model, [panel.message('user', p0)], max_tokens=max_tok, barrier=bar)
                    f1 = ex.submit(sse_chat_direct, api_key, model, [panel.message('user', p1)], max_tokens=max_tok, barrier=bar)
                    r0, r1 = f0.result(), f1.result()
                ov = compute_overlap_metrics([r0, r1], t_start)
                ok0 = ok1 = True
                if t0_spec is not None:
                    ok0, _ = panel.code_score(r0['content'], t0_spec)
                    ok1, _ = panel.code_score(r1['content'], t1_spec)
                    all_scored_ok = all_scored_ok and ok0 and ok1
                if pname.startswith('code_gen_pair'):
                    agg_rates.append(ov['agg_decode_tps'])
                    per_agent_rates.extend(ov['per_agent_tps'])
                ttfts.extend(ov['ttfts_s'])
                out['concurrent_pairs'].append({'pair': pname, **ov, 'correct': [ok0, ok1]})

            # 2. Simultaneous 2x16K prefill test (critical for Lever P3 STRATA_COALESCE_PREFILL)
            if measure_2x16k_prefill:
                runs_2x16k = []
                for rep in range(2):
                    n0, n1 = secrets.token_hex(7), secrets.token_hex(7)
                    p0 = make_filler_prompt(n0, 16384)
                    p1 = make_filler_prompt(n1, 16384)
                    bar = threading.Barrier(2)
                    t0 = time.monotonic()
                    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                        f0 = ex.submit(sse_chat_direct, api_key, model, [panel.message('user', p0)], max_tokens=32, timeout=240, barrier=bar)
                        f1 = ex.submit(sse_chat_direct, api_key, model, [panel.message('user', p1)], max_tokens=32, timeout=240, barrier=bar)
                        r0, r1 = f0.result(), f1.result()
                    wall_s = round(time.monotonic() - t0, 3)
                    g0 = r0['content'].strip().strip('`').strip()
                    g1 = r1['content'].strip().strip('`').strip()
                    runs_2x16k.append({
                        'rep': rep,
                        'wall_both_s': wall_s,
                        'prompt_tokens': [r0['prompt_tokens'], r1['prompt_tokens']],
                        'ttfts_s': [r0['ttft_s'], r1['ttft_s']],
                        'max_ttft_s': round(max(r0['ttft_s'], r1['ttft_s']), 4),
                        'agg_prefill_tps': round((r0['prompt_tokens'] + r1['prompt_tokens']) / max(max(r0['ttft_s'], r1['ttft_s']), 1e-6), 2),
                        'needles_ok': [g0 == n0, g1 == n1],
                        'passed': (g0 == n0 and g1 == n1),
                    })
                out['simultaneous_2x16k_prefill'] = {
                    'runs': runs_2x16k,
                    'median_wall_s': round(statistics.median(x['wall_both_s'] for x in runs_2x16k), 3),
                    'median_max_ttft_s': round(statistics.median(x['max_ttft_s'] for x in runs_2x16k), 4),
                    'median_agg_prefill_tps': round(statistics.median(x['agg_prefill_tps'] for x in runs_2x16k), 2),
                    'all_needles_ok': all(x['passed'] for x in runs_2x16k),
                }

            # 3. Warm-prefix retention check (12K main -> 4K subagent -> 12K follow-up)
            shared_prefix = make_filler_prompt('KVCACHE-KEEP-42', 12000)
            m1 = sse_chat_direct(api_key, model, [panel.message('user', shared_prefix)], max_tokens=32, extra={'cache_prompt': True})
            sub = sse_chat_direct(api_key, model, [panel.message('user', make_filler_prompt('SUBAGENT-99', 4096))], max_tokens=32, extra={'cache_prompt': True})
            m2 = sse_chat_direct(
                api_key, model,
                [
                    panel.message('user', shared_prefix),
                    panel.message('assistant', m1['content']),
                    panel.message('user', 'Confirm the verification key again in one token.'),
                ],
                max_tokens=32,
                extra={'cache_prompt': True},
            )
            out['prefix_retention'] = {
                'main_turn1_prompt_tokens': m1['prompt_tokens'],
                'main_turn1_ttft_s': m1['ttft_s'],
                'subagent_ttft_s': sub['ttft_s'],
                'main_turn2_prompt_tokens': m2['prompt_tokens'],
                'main_turn2_cached_tokens': m2['cached_tokens'],
                'main_turn2_ttft_s': m2['ttft_s'],
                'retained_ok': (m2['cached_tokens'] >= 8000 and m2['ttft_s'] < m1['ttft_s'] * 0.5),
            }

            # 4. Solo 1-agent decode check
            r_solo_code = sse_chat_direct(
                api_key, model,
                [panel.message('user', f'Run {secrets.token_hex(3)}. Write a clean Python 3 balanced AVL tree implementation with insert and in-order traversal. Output code only.')],
                max_tokens=320,
            )
            r_solo_prose = sse_chat_direct(
                api_key, model,
                [panel.message('user', f'Run {secrets.token_hex(3)}. Explain how MVCC snapshot isolation works in PostgreSQL in about 220 words of clear technical prose.')],
                max_tokens=320,
            )
            out['solo'] = {
                'code_decode_tps': r_solo_code['wall_decode_tps'],
                'prose_decode_tps': r_solo_prose['wall_decode_tps'],
                'code_ttft_s': r_solo_code['ttft_s'],
            }

            # 5. Optional long-context needles (65K / 128K for --kv-resident validation)
            if needle_targets:
                out['needles'] = run_long_needles_direct(api_key, model, needle_targets)

        out['memory'] = mon.summary()
    out['engine_logs'] = parse_strata_logs(run_dir / 'engine.log', run_dir / 'server.log')
    needles_ok = all(r['exact_ok'] and r['gpu_free_mib'] >= VRAM_FLOOR_MIB for r in out.get('needles', []))
    out['summary'] = {
        'concurrent_agg_decode_tps': round(statistics.mean(agg_rates), 2),
        'concurrent_per_agent_median_tps': round(statistics.median(per_agent_rates), 2),
        'solo_code_tps': out['solo']['code_decode_tps'],
        'solo_prose_tps': out['solo']['prose_decode_tps'],
        'median_ttft_s': round(statistics.median(ttfts), 4),
        'prefill_2x16k_wall_s': out.get('simultaneous_2x16k_prefill', {}).get('median_wall_s'),
        'prefill_2x16k_max_ttft_s': out.get('simultaneous_2x16k_prefill', {}).get('median_max_ttft_s'),
        'prefill_2x16k_tps': out.get('simultaneous_2x16k_prefill', {}).get('median_agg_prefill_tps'),
        'scored_coding_ok': all_scored_ok,
        'prefix_retained_ok': out['prefix_retention']['retained_ok'],
        'needles_ok': needles_ok,
        'resident_experts': out['engine_logs']['resident_experts'],
        'resident_pct': out['engine_logs']['resident_pct'],
        'coread_completed': out['engine_logs']['coread_completed'],
        'gpu_free_min_mib': out['memory']['gpu_free_min_mib'],
        'ram_avail_min_gib': out['memory']['host_available_min_gib'],
        'swap_max_bytes': out['memory']['swap_max_bytes'],
        'floors_ok': out['memory']['floors_ok'],
    }
    print(f"P1_SCORE [{label}] ({cand['name']}):", json.dumps(out['summary']), flush=True)
    return out


def aba_phase1_lever(
    control_cand: dict,
    test_cand: dict,
    lever_name: str,
    api_key: str,
    work_dir: Path,
    *,
    primary_metric: str = 'concurrent_agg_decode_tps',
    higher_is_better: bool = True,
    measure_2x16k_prefill: bool = False,
    b_needle_targets: list[int] | None = None,
) -> dict:
    """Sybil A/B/A comparison: A1 -> B -> A2; candidate wins iff B beats BOTH A1 and A2 beyond noise."""
    print(f"\n=== PHASE 1 ABA [{lever_name}]: {control_cand['name']} vs {test_cand['name']} ===", flush=True)
    a1 = score_2x128k_candidate(
        control_cand, f'{lever_name}_A1', api_key, work_dir,
        measure_2x16k_prefill=measure_2x16k_prefill,
    )
    try:
        b = score_2x128k_candidate(
            test_cand, f'{lever_name}_B', api_key, work_dir,
            measure_2x16k_prefill=measure_2x16k_prefill,
            needle_targets=b_needle_targets,
        )
    except Exception as exc:
        print(f"ABA [{lever_name}] CANDIDATE FAILED: {exc}", flush=True)
        return {
            'lever': lever_name,
            'control': control_cand['name'],
            'candidate': test_cand['name'],
            'passed': False,
            'error': repr(exc),
            'A1': a1,
        }
    a2 = score_2x128k_candidate(
        control_cand, f'{lever_name}_A2', api_key, work_dir,
        measure_2x16k_prefill=measure_2x16k_prefill,
    )

    a1_v = float(a1['summary'][primary_metric])
    b_v = float(b['summary'][primary_metric])
    a2_v = float(a2['summary'][primary_metric])
    noise = abs(a1_v - a2_v) / max(min(a1_v, a2_v), 1e-6)
    if higher_is_better:
        worst_ctrl = max(a1_v, a2_v)
        worst_gain = (b_v - worst_ctrl) / max(worst_ctrl, 1e-6)
        beats_both = b_v > worst_ctrl
    else:
        worst_ctrl = min(a1_v, a2_v)
        worst_gain = (worst_ctrl - b_v) / max(worst_ctrl, 1e-6)
        beats_both = b_v < worst_ctrl

    # Guardrails: decode & solo must not regress >4%
    dec_ctrl = min(a1['summary']['concurrent_agg_decode_tps'], a2['summary']['concurrent_agg_decode_tps'])
    dec_gain = (b['summary']['concurrent_agg_decode_tps'] - dec_ctrl) / max(dec_ctrl, 1e-6)
    solo_ctrl = min(a1['summary']['solo_code_tps'], a2['summary']['solo_code_tps'])
    solo_gain = (b['summary']['solo_code_tps'] - solo_ctrl) / max(solo_ctrl, 1e-6)

    pf_needles_ok = b.get('simultaneous_2x16k_prefill', {}).get('all_needles_ok', True)
    valid = (
        b['summary']['floors_ok']
        and b['summary']['scored_coding_ok']
        and b['summary']['needles_ok']
        and pf_needles_ok
        and b['engine_logs']['nonfinite_events'] == 0
    )
    passed = (
        valid
        and beats_both
        and (worst_gain > max(noise, 0.015))
        and (dec_gain >= -0.04)
        and (solo_gain >= -0.05)
    )
    verdict = {
        'lever': lever_name,
        'primary_metric': primary_metric,
        'higher_is_better': higher_is_better,
        'control': control_cand['name'],
        'candidate': test_cand['name'],
        'passed': passed,
        'valid': valid,
        'A1_val': a1_v,
        'B_val': b_v,
        'A2_val': a2_v,
        'noise': round(noise, 4),
        'worst_gain': round(worst_gain, 4),
        'decode_gain': round(dec_gain, 4),
        'solo_gain': round(solo_gain, 4),
        'b_resident_experts': b['summary']['resident_experts'],
        'b_resident_pct': b['summary']['resident_pct'],
        'b_gpu_free_min_mib': b['summary']['gpu_free_min_mib'],
        'A1': a1,
        'B': b,
        'A2': a2,
    }
    print(
        f"ABA_VERDICT [{lever_name}]: passed={passed} metric={primary_metric} "
        f"A1={a1_v} B={b_v} A2={a2_v} worst_gain={worst_gain:+.2%} noise={noise:.2%} "
        f"res_exp={b['summary']['resident_experts']} ({b['summary']['resident_pct']}%) "
        f"vram_free={b['summary']['gpu_free_min_mib']}MiB",
        flush=True,
    )
    return verdict


# ---------------------------------------------------------------------------
# Phase 2: 4x True Parallel Subagents scorer
# ---------------------------------------------------------------------------
def score_4x_candidate(cand: dict, api_key: str, work_dir: Path) -> dict:
    """Full 4-slot qualification & parallel throughput benchmark."""
    run_dir = work_dir / f"phase2_{cand['name']}_{time.monotonic_ns()}"
    model = cand['model_name']
    needle_targets = [64000] if cand['max_context'] <= 65536 else [65536, 128000]
    set_gpu_state('switching', active_arm=cand['name'], current_run_id=run_dir.name)
    out = {
        'candidate': cand['name'],
        'parallel': cand['parallel'],
        'max_context': cand['max_context'],
        'kv': cand['kv'],
        'kv_resident': cand['kv_resident'],
        'vram_reserve_mib': cand['vram_reserve_mib'],
        'extra_env': cand['extra_env'],
        'parallel_4x_code_bursts': [],
    }
    with DirectStrataServer(cand, api_key, run_dir) as srv:
        out['load_s'] = srv.load_s
        out['slots'] = srv.slots
        set_gpu_state('scoring', active_arm=cand['name'], current_run_id=run_dir.name)
        with TelemetrySampler(watched_pid=srv.proc.pid if srv.proc else None) as mon:
            # 0. Warmup all 4 slots simultaneously
            bar = threading.Barrier(4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        sse_chat_direct, api_key, model,
                        [panel.message('user', f'Warmup slot {i}: reply ok.')],
                        max_tokens=16, barrier=bar,
                    )
                    for i in range(4)
                ]
                for f in futs:
                    f.result()

            # 1. Two 4-simultaneous overlapping coding streams (320 tokens each)
            coding_bursts = [
                (
                    'burst_1',
                    [
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 thread-safe LRU cache with TTL expiration using a doubly linked list. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 binary min-heap priority queue supporting push, pop, peek, and decrease-key. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 token-bucket rate limiter class supporting burst capacity, async wait, and per-key buckets. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 trie (prefix tree) supporting insert, search, starts_with, delete, and autocomplete top-k. Output code only.',
                    ],
                ),
                (
                    'burst_2',
                    [
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 disjoint-set union (union-find) with path compression, union by rank, and rollback support. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 ring buffer (circular queue) with thread-safe blocking put/get and overflow metrics. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 consistent hashing ring with virtual nodes, node addition/removal, and key lookup. Output code only.',
                        f'Run {secrets.token_hex(3)}. Write a self-contained Python 3 async task scheduler supporting cron-like intervals, jitter, retries, and graceful shutdown. Output code only.',
                    ],
                ),
            ]
            for bname, prompts in coding_bursts:
                bar = threading.Barrier(4)
                t0 = time.monotonic()
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                    futs = [
                        ex.submit(
                            sse_chat_direct, api_key, model,
                            [panel.message('user', p)],
                            max_tokens=320, barrier=bar,
                        )
                        for p in prompts
                    ]
                    res_list = [f.result() for f in futs]
                ov = compute_overlap_metrics(res_list, t0)
                out['parallel_4x_code_bursts'].append({'burst': bname, **ov})

            # 2. Four simultaneous overlapping 8K prefills (with exact needle check)
            needles_8k = [secrets.token_hex(7) for _ in range(4)]
            prompts_8k = [make_filler_prompt(nd, 8192) for nd in needles_8k]
            bar = threading.Barrier(4)
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        sse_chat_direct, api_key, model,
                        [panel.message('user', p)],
                        max_tokens=32, timeout=240, barrier=bar,
                    )
                    for p in prompts_8k
                ]
                res_8k = [f.result() for f in futs]
            wall_8k = round(time.monotonic() - t0, 3)
            got_8k = [r['content'].strip().strip('`').strip() for r in res_8k]
            ok_8k = [g == exp for g, exp in zip(got_8k, needles_8k)]
            total_ptoks_8k = sum(r['prompt_tokens'] for r in res_8k)
            max_ttft_8k = max(r['ttft_s'] for r in res_8k)
            out['parallel_4x_8k_prefill'] = {
                'wall_all_s': wall_8k,
                'prompt_tokens': [r['prompt_tokens'] for r in res_8k],
                'ttfts_s': [r['ttft_s'] for r in res_8k],
                'max_ttft_s': round(max_ttft_8k, 4),
                'agg_prefill_tps': round(total_ptoks_8k / max(max_ttft_8k, 1e-6), 2),
                'wall_prefill_tps': round(total_ptoks_8k / max(wall_8k, 1e-6), 2),
                'needles_ok': ok_8k,
                'all_needles_ok': all(ok_8k),
            }

            # 3. Solo 1-agent decode (verify solo stays ~290-300+ tok/s when 3 slots idle)
            r_solo_code = sse_chat_direct(
                api_key, model,
                [panel.message('user', f'Run {secrets.token_hex(3)}. Write a clean Python 3 balanced AVL tree implementation with insert and in-order traversal. Output code only.')],
                max_tokens=320,
            )
            r_solo_prose = sse_chat_direct(
                api_key, model,
                [panel.message('user', f'Run {secrets.token_hex(3)}. Explain how MVCC snapshot isolation works in PostgreSQL in about 220 words of clear technical prose.')],
                max_tokens=320,
            )
            out['solo'] = {
                'code_decode_tps': r_solo_code['wall_decode_tps'],
                'prose_decode_tps': r_solo_prose['wall_decode_tps'],
                'code_ttft_s': r_solo_code['ttft_s'],
                'prose_ttft_s': r_solo_prose['ttft_s'],
            }

            # 4. Prefix retention across 4 agents sharing a ~4K coding system prompt
            sys_prompt = make_shared_coding_system_prompt(4096)
            agent_tags = [f'AGENT-{i}-{secrets.token_hex(3)}' for i in range(4)]
            t1_msgs = [
                [
                    panel.message('system', sys_prompt),
                    panel.message('user', f'You are {tag}. Acknowledge your agent ID in one short sentence.'),
                ]
                for tag in agent_tags
            ]
            bar = threading.Barrier(4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        sse_chat_direct, api_key, model, msgs,
                        max_tokens=32, extra={'cache_prompt': True}, barrier=bar,
                    )
                    for msgs in t1_msgs
                ]
                t1_res = [f.result() for f in futs]

            t2_msgs = [
                t1_msgs[i] + [
                    panel.message('assistant', t1_res[i]['content']),
                    panel.message('user', f'Repeat only your exact agent ID {agent_tags[i]}.'),
                ]
                for i in range(4)
            ]
            bar = threading.Barrier(4)
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        sse_chat_direct, api_key, model, msgs,
                        max_tokens=32, extra={'cache_prompt': True}, barrier=bar,
                    )
                    for msgs in t2_msgs
                ]
                t2_res = [f.result() for f in futs]

            t2_cached = [r['cached_tokens'] for r in t2_res]
            t1_ttfts = [r['ttft_s'] for r in t1_res]
            t2_ttfts = [r['ttft_s'] for r in t2_res]
            out['prefix_retention_4x'] = {
                'turn1_prompt_tokens': [r['prompt_tokens'] for r in t1_res],
                'turn1_ttfts_s': t1_ttfts,
                'turn2_prompt_tokens': [r['prompt_tokens'] for r in t2_res],
                'turn2_cached_tokens': t2_cached,
                'turn2_ttfts_s': t2_ttfts,
                'slots_hitting_cache': sum(1 for c in t2_cached if c >= 3000),
                'retained_ok': (sum(1 for c in t2_cached if c >= 3000) >= 3 and statistics.median(t2_ttfts) < statistics.median(t1_ttfts) * 0.7),
            }

            # 5. Four simultaneous scored coding tasks (panel.TASKS[0..3], 152/152 cases)
            bar = threading.Barrier(4)
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [
                    ex.submit(
                        sse_chat_direct, api_key, model,
                        [panel.message('user', panel.LANG + task[2])],
                        max_tokens=384, barrier=bar,
                    )
                    for task in panel.TASKS[:4]
                ]
                scored_res = [f.result() for f in futs]
            scored_ov = compute_overlap_metrics(scored_res, t0)
            scored_details = []
            passed_cases = total_cases = 0
            all_tasks_ok = True
            for task, r in zip(panel.TASKS[:4], scored_res):
                ok, meta = panel.code_score(r['content'], task)
                all_tasks_ok = all_tasks_ok and ok
                passed_cases += meta.get('passed', 0)
                total_cases += meta['case_count']
                scored_details.append({'task': task[0], 'ok': ok, **meta, 'ttft_s': r['ttft_s'], 'per_agent_tps': r['wall_decode_tps']})
            out['scored_4x_coding'] = {
                'passed_cases': passed_cases,
                'total_cases': total_cases,
                'all_correct': all_tasks_ok and passed_cases == total_cases,
                'overlap': scored_ov,
                'tasks': scored_details,
            }

            # 6. Long-context needle (64K for 4x64k, 65K + 128K for 4x128k)
            out['needles'] = run_long_needles_direct(api_key, model, needle_targets)

        out['memory'] = mon.summary()

    out['engine_logs'] = parse_strata_logs(run_dir / 'engine.log', run_dir / 'server.log')
    agg_4x = statistics.mean(b['agg_decode_tps'] for b in out['parallel_4x_code_bursts'])
    wall_agg_4x = statistics.mean(b['wall_agg_tps'] for b in out['parallel_4x_code_bursts'])
    per_agent_4x = statistics.median(
        r for b in out['parallel_4x_code_bursts'] for r in b['per_agent_tps']
    )
    overlap_4x = statistics.mean(b['all_n_overlap_ratio'] for b in out['parallel_4x_code_bursts'])
    concurrency_4x = statistics.mean(b['mean_active_concurrency'] for b in out['parallel_4x_code_bursts'])
    needles_ok = all(r['exact_ok'] and r['gpu_free_mib'] >= VRAM_FLOOR_MIB for r in out['needles'])
    true_par_ok = all(b['true_parallel_ok'] for b in out['parallel_4x_code_bursts'])

    out['summary'] = {
        'agg_4x_decode_tps': round(agg_4x, 2),
        'wall_4x_agg_tps': round(wall_agg_4x, 2),
        'per_agent_4x_median_tps': round(per_agent_4x, 2),
        'overlap_4x_ratio': round(overlap_4x, 4),
        'mean_active_concurrency': round(concurrency_4x, 3),
        'true_parallel_ok': true_par_ok,
        'prefill_4x8k_wall_s': out['parallel_4x_8k_prefill']['wall_all_s'],
        'prefill_4x8k_max_ttft_s': out['parallel_4x_8k_prefill']['max_ttft_s'],
        'prefill_4x8k_agg_tps': out['parallel_4x_8k_prefill']['agg_prefill_tps'],
        'prefill_4x8k_needles_ok': out['parallel_4x_8k_prefill']['all_needles_ok'],
        'solo_code_tps': out['solo']['code_decode_tps'],
        'solo_prose_tps': out['solo']['prose_decode_tps'],
        'prefix_4x_slots_hit': out['prefix_retention_4x']['slots_hitting_cache'],
        'prefix_4x_retained_ok': out['prefix_retention_4x']['retained_ok'],
        'scored_4x_cases': f"{out['scored_4x_coding']['passed_cases']}/{out['scored_4x_coding']['total_cases']}",
        'scored_4x_ok': out['scored_4x_coding']['all_correct'],
        'long_needles_ok': needles_ok,
        'resident_experts': out['engine_logs']['resident_experts'],
        'resident_pct': out['engine_logs']['resident_pct'],
        'coread_completed': out['engine_logs']['coread_completed'],
        'gpu_free_min_mib': out['memory']['gpu_free_min_mib'],
        'ram_avail_min_gib': out['memory']['host_available_min_gib'],
        'swap_max_bytes': out['memory']['swap_max_bytes'],
        'floors_ok': out['memory']['floors_ok'],
        'qualified': (
            out['memory']['floors_ok']
            and true_par_ok
            and out['scored_4x_coding']['all_correct']
            and out['parallel_4x_8k_prefill']['all_needles_ok']
            and needles_ok
            and out['engine_logs']['nonfinite_events'] == 0
        ),
    }
    print(f"PHASE2_4X_SCORE [{cand['name']}]:", json.dumps(out['summary']), flush=True)
    return out


# ---------------------------------------------------------------------------
# Campaign builders
# ---------------------------------------------------------------------------
def build_phase1_plan(force_p1: bool = False) -> dict:
    base_2x128k = build_strata_candidate(
        '2x128k_base_bmtp1_kvk8v4_vr2048',
        parallel=2,
        max_context=131072,
        kv='k8v4',
        vram_reserve_mib=2048,
        kv_resident=None,
        model_name='qwen4-strata-2x128k',
    )
    p1_cand = build_strata_candidate(
        '2x128k_p1_batch_mtp_fused',
        parallel=2,
        max_context=131072,
        kv='k8v4',
        vram_reserve_mib=2048,
        kv_resident=None,
        extra_env={'STRATA_BATCH_MTP_FUSED': '1'},
        model_name='qwen4-strata-2x128k',
    )
    p2_cand = build_strata_candidate(
        '2x128k_p2_kvr16384',
        parallel=2,
        max_context=131072,
        kv='k8v4',
        vram_reserve_mib=2048,
        kv_resident=16384,
        model_name='qwen4-strata-2x128k',
    )
    p3_env = {
        'STRATA_COALESCE_PREFILL': '4',
        'STRATA_COALESCE_WAIT_MS': '25',
        'STRATA_COALESCE_MIN_REQS': '2',
        'STRATA_COALESCE_TOKENS': '65536',
    }
    return {
        'base': base_2x128k,
        'p1_fused': p1_cand,
        'p1_skipped': not force_p1,
        'p2_kvr16k': p2_cand,
        'p3_coalesce_env': p3_env,
    }


def build_phase2_candidates(best_extra_env: dict[str, str]) -> list[dict]:
    return [
        build_strata_candidate(
            '4x64k_k8v4',
            parallel=4,
            max_context=65536,
            kv='k8v4',
            vram_reserve_mib=1536,
            kv_resident=None,
            extra_env=best_extra_env,
            model_name='qwen4-strata-4x64k',
        ),
        build_strata_candidate(
            '4x64k_q4_0',
            parallel=4,
            max_context=65536,
            kv='q4_0',
            vram_reserve_mib=1536,
            kv_resident=None,
            extra_env=best_extra_env,
            model_name='qwen4-strata-4x64k',
        ),
        build_strata_candidate(
            '4x128k_kvr16k',
            parallel=4,
            max_context=131072,
            kv='k8v4',
            vram_reserve_mib=1536,
            kv_resident=16384,
            extra_env=best_extra_env,
            model_name='qwen4-strata-4x128k',
        ),
    ]


def write_receipt_atomic(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        'w', dir=path.parent, prefix='.strata-parallel-opt.', delete=False, encoding='utf-8'
    ) as tf:
        tmp = Path(tf.name)
        try:
            json.dump(doc, tf, indent=2)
            tf.write('\n')
            tf.flush()
            os.fsync(tf.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.chmod(tmp, 0o600)
    os.replace(tmp, path)


def run_dry_run(args: argparse.Namespace) -> int:
    missing = validate_runtime_files()
    p1_plan = build_phase1_plan(force_p1=args.force_p1)
    coalesce_env = dict(p1_plan['p3_coalesce_env']) if args.coalesce_4x != 'off' else {}
    p2_cands = build_phase2_candidates(coalesce_env)

    preview = {
        'dry_run': True,
        'phase': args.phase,
        'timestamp_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'runtime_check': {
            'ok': len(missing) == 0,
            'missing': missing,
            'strata_exe': str(_QWEN4_STRATA_EXE),
            'python_exe': str(_PYTHON),
            'picker_native_py': str(_PICKER_NATIVE_PY),
            'campaign_lock': str(CAMPAIGN_LOCK),
            'switch_lock': str(SWITCH_LOCK),
            'receipt_path': str(RECEIPT),
        },
        'code_audit_findings': CODE_AUDIT_FINDINGS,
        'phase1_plan': {
            'enabled': args.phase in ('2x128k', 'all'),
            'base_candidate': p1_plan['base'],
            'lever_P1_batch_mtp_fused': {
                'skipped': p1_plan['p1_skipped'],
                'reason': CODE_AUDIT_FINDINGS['P1_STRATA_BATCH_MTP_FUSED']['reason'],
                'candidate': p1_plan['p1_fused'],
            },
            'lever_P2_kv_resident_16384': {
                'candidate': p1_plan['p2_kvr16k'],
                'needle_targets': [65536, 128000],
            },
            'lever_P3_coalesce_prefill': {
                'extra_env': p1_plan['p3_coalesce_env'],
                'measurement': 'simultaneous 2x16K prefill wall time & TTFTs + 2-agent decode + prefix retention',
            },
        },
        'phase2_plan': {
            'enabled': args.phase in ('4x', 'all'),
            'coalesce_4x_mode': args.coalesce_4x,
            'candidates': [
                {
                    **c,
                    'sample_launch_cmd': [str(_PYTHON), '-B', str(_PICKER_NATIVE_PY), '<run_dir>/native-config.json'],
                    'sample_engine_args': c['args'],
                }
                for c in p2_cands
            ],
        },
        'restore_command': [
            'flock', '-xn', '--close', str(SWITCH_LOCK),
            str(SWITCH_SCRIPT), '--switch-lease', 'local', FALLBACK_MODEL,
        ],
    }
    print(json.dumps(preview, indent=2))
    if missing:
        print(f'DRY_RUN_FAILED: missing files: {missing}', file=sys.stderr)
        return 1
    print('DRY_RUN_OK: all binaries, weights, scripts, and candidate configs verified (GPU untouched).')
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description='Sybil parallel subagent optimization campaign for Qwen4-35B-A3B on Strata'
    )
    parser.add_argument(
        '--phase',
        choices=('2x128k', '4x', 'all'),
        default='all',
        help='Optimization phase to run (default: all)',
    )
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Validate files, locks, and constructed commands without touching GPU or picker-local.service',
    )
    parser.add_argument(
        '--force-p1',
        action='store_true',
        help='Force running Lever P1 (STRATA_BATCH_MTP_FUSED=1) despite Step 1 audit crash finding',
    )
    parser.add_argument(
        '--coalesce-4x',
        choices=('auto', 'on', 'off'),
        default='auto',
        help='Whether Phase 2 4x candidates enable STRATA_COALESCE_PREFILL (auto: follow Phase 1 P3 verdict, or on if standalone)',
    )
    args = parser.parse_args()

    if args.dry_run:
        return run_dry_run(args)

    os.umask(0o077)
    missing = validate_runtime_files()
    if missing:
        raise FileNotFoundError(f'Runtime preflight failed: {missing}')

    api_key = load_api_key()
    started = time.time()
    work_dir = HERE / f'strata-parallel-opt-{time.time_ns()}'
    work_dir.mkdir(mode=0o700, parents=True)

    receipt = {
        'status': 'running',
        'started_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'phase': args.phase,
        'work_dir': str(work_dir),
        'code_audit_findings': CODE_AUDIT_FINDINGS,
        'phase1_2x128k': None,
        'phase2_4x': None,
        'best_2x128k_config': None,
        'best_4x_config': None,
        'restore_fallback_s': None,
    }
    set_worker('strata-parallel-opt', status='running', pid=os.getpid(), receipt=str(RECEIPT))

    # Acquire campaign lock (held across the entire campaign)
    CAMPAIGN_LOCK.parent.mkdir(parents=True, exist_ok=True)
    require_shared_data_root()
    with CAMPAIGN_LOCK.open('a+b') as camp_fh:
        fcntl.flock(camp_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        switch_fh = None
        try:
            # Acquire switch lock while stopping picker-local.service and running direct Strata on :8080
            switch_fh = SWITCH_LOCK.open('a+b')
            fcntl.flock(switch_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            set_gpu_state('switching', active_arm='strata-parallel-opt', current_run_id=work_dir.name)
            stop_picker_local()

            p1_plan = build_phase1_plan(force_p1=args.force_p1)
            best_extra_env: dict[str, str] = {}

            # ---------------------------------------------------------------
            # Phase 1: 2x128K single-lever A/B/A
            # ---------------------------------------------------------------
            if args.phase in ('2x128k', 'all'):
                p1_out = {'levers': [], 'winner': None}
                current_winner = copy.deepcopy(p1_plan['base'])

                # Lever P1: STRATA_BATCH_MTP_FUSED=1
                if p1_plan['p1_skipped']:
                    p1_rec = {
                        'lever': 'P1_STRATA_BATCH_MTP_FUSED',
                        'skipped': True,
                        'passed': False,
                        'reason': CODE_AUDIT_FINDINGS['P1_STRATA_BATCH_MTP_FUSED']['reason'],
                    }
                    p1_out['levers'].append(p1_rec)
                    print('PHASE 1 [P1_STRATA_BATCH_MTP_FUSED]: SKIPPED per Step 1 code audit.', flush=True)
                else:
                    cand_p1 = copy.deepcopy(current_winner)
                    cand_p1['name'] = current_winner['name'] + '_bmtpfused1'
                    cand_p1['extra_env'] = {**current_winner['extra_env'], 'STRATA_BATCH_MTP_FUSED': '1'}
                    r_p1 = aba_phase1_lever(
                        current_winner, cand_p1, 'P1_STRATA_BATCH_MTP_FUSED', api_key, work_dir,
                        primary_metric='concurrent_agg_decode_tps', higher_is_better=True,
                    )
                    p1_out['levers'].append(r_p1)
                    if r_p1['passed']:
                        current_winner = cand_p1
                        best_extra_env['STRATA_BATCH_MTP_FUSED'] = '1'

                # Lever P2: --kv-resident 16384 (+ 65K/128K needle verification)
                cand_p2 = build_strata_candidate(
                    '2x128k_kvr16384',
                    parallel=2,
                    max_context=131072,
                    kv='k8v4',
                    vram_reserve_mib=2048,
                    kv_resident=16384,
                    extra_env=current_winner['extra_env'],
                    model_name='qwen4-strata-2x128k',
                )
                r_p2 = aba_phase1_lever(
                    current_winner, cand_p2, 'P2_KV_RESIDENT_16384', api_key, work_dir,
                    primary_metric='concurrent_agg_decode_tps', higher_is_better=True,
                    b_needle_targets=[65536, 128000],
                )
                p1_out['levers'].append(r_p2)
                if r_p2['passed']:
                    current_winner = cand_p2

                # Lever P3: STRATA_COALESCE_PREFILL=4 + WAIT_MS=25 + MIN_REQS=2 + TOKENS=65536
                cand_p3 = copy.deepcopy(current_winner)
                cand_p3['name'] = current_winner['name'] + '_coalesce4'
                cand_p3['extra_env'] = {**current_winner['extra_env'], **p1_plan['p3_coalesce_env']}
                r_p3 = aba_phase1_lever(
                    current_winner, cand_p3, 'P3_COALESCE_PREFILL', api_key, work_dir,
                    primary_metric='prefill_2x16k_wall_s', higher_is_better=False,
                    measure_2x16k_prefill=True,
                )
                p1_out['levers'].append(r_p3)
                if r_p3['passed']:
                    current_winner = cand_p3
                    best_extra_env.update(p1_plan['p3_coalesce_env'])

                p1_out['winner'] = current_winner
                receipt['phase1_2x128k'] = p1_out
                receipt['best_2x128k_config'] = current_winner
                write_receipt_atomic(RECEIPT, receipt)

            # ---------------------------------------------------------------
            # Phase 2: 4x True Parallel Subagents
            # ---------------------------------------------------------------
            if args.phase in ('4x', 'all'):
                if args.coalesce_4x == 'on':
                    p2_env = {**best_extra_env, **p1_plan['p3_coalesce_env']}
                elif args.coalesce_4x == 'off':
                    p2_env = {k: v for k, v in best_extra_env.items() if not k.startswith('STRATA_COALESCE_')}
                else:
                    # auto: inherit Phase 1 winning levers, or enable coalescing if Phase 2 ran standalone
                    if args.phase == '4x':
                        p2_env = dict(p1_plan['p3_coalesce_env'])
                    else:
                        p2_env = dict(best_extra_env)

                p2_candidates = build_phase2_candidates(p2_env)
                p2_results = []
                for cand in p2_candidates:
                    print(f"\n=== PHASE 2 4X CANDIDATE: {cand['name']} ===", flush=True)
                    try:
                        res = score_4x_candidate(cand, api_key, work_dir)
                    except Exception as exc:
                        print(f"PHASE 2 [{cand['name']}] FAILED: {exc}", flush=True)
                        res = {'candidate': cand['name'], 'failed': True, 'error': repr(exc), 'summary': {'qualified': False}}
                    p2_results.append(res)
                    receipt['phase2_4x'] = {'extra_env': p2_env, 'candidates': p2_results}
                    write_receipt_atomic(RECEIPT, receipt)

                qualified = [r for r in p2_results if (r.get('summary') or {}).get('qualified')]
                best_4x = max(qualified, key=lambda r: r['summary']['agg_4x_decode_tps']) if qualified else None
                receipt['phase2_4x'] = {
                    'extra_env': p2_env,
                    'candidates': p2_results,
                    'winner': best_4x['candidate'] if best_4x else None,
                }
                receipt['best_4x_config'] = best_4x['candidate'] if best_4x else None

            receipt['status'] = 'completed'
        except BaseException as exc:
            receipt['status'] = 'failed'
            receipt['error'] = repr(exc)
            raise
        finally:
            # Release switch lock so switch-engine.sh can acquire it cleanly
            if switch_fh is not None:
                try:
                    fcntl.flock(switch_fh, fcntl.LOCK_UN)
                except OSError:
                    pass
                try:
                    switch_fh.close()
                except OSError:
                    pass
                switch_fh = None

            # Always restore qwen4-35b-a3b (e4-t13-u256)
            try:
                set_gpu_state('switching', active_arm=FALLBACK_ARM, current_run_id=work_dir.name + '-restore')
                receipt['restore_fallback_s'] = restore_fallback_qwen4(work_dir)
                set_gpu_state('idle', active_arm=FALLBACK_ARM)
            except Exception as restore_exc:
                receipt['restore_error'] = repr(restore_exc)
                set_gpu_state('error', active_arm=FALLBACK_ARM, current_run_id=work_dir.name + '-restore-failed')
            receipt['elapsed_s'] = round(time.time() - started, 2)
            receipt['finished_utc'] = dt.datetime.now(dt.timezone.utc).isoformat()
            write_receipt_atomic(RECEIPT, receipt)
            set_worker(
                'strata-parallel-opt',
                status=receipt['status'],
                receipt=str(RECEIPT),
                best_2x128k=(receipt.get('best_2x128k_config') or {}).get('name'),
                best_4x=receipt.get('best_4x_config'),
            )
            print('\nSTRATA_PARALLEL_OPT_DONE ' + str(RECEIPT), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
