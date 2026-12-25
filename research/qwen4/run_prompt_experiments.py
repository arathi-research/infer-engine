#!/usr/bin/env python3
"""Comprehensive real-world prompt experiment suite for qwen4-strata-4x128k on infer.

Runs 6 experiments through the production :8090 context-router and live `omp` CLI,
captures GPU VRAM / host RAM / swap telemetry throughout, writes a clean JSON receipt
(with zero secrets) to workers/strata-4x128k-prompt-experiments.json, and always
restores qwen4-35b-a3b in a finally block.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import http.client
import json
import os
import re
import secrets
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from contextlib import closing
from pathlib import Path
from gpu_data_root import require_shared_data_root
from typing import Any

import yaml

BASE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'inference-skill-20261117')
APP = Path.home() / 'app/infer-server'
HERE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/optimization')
CAMPAIGN_LOCK = BASE / '.next128-gpu-campaign.lock'
SWITCH_LOCK = APP / '.engine-state.switch.lock'
MODELS_YML = Path.home() / '.omp/agent/models.yml'
RECEIPT = HERE / 'workers/strata-4x128k-prompt-experiments.json'
SANDBOX_DIR = Path('/tmp/qwen4-exp-sandbox')

ROUTER_HOST = '127.0.0.1'
ROUTER_PORT = 8090
UPSTREAM_PORT = 8080
MODEL = 'qwen4-strata-4x128k'
FALLBACK = 'qwen4-35b-a3b'


# ---------------------------------------------------------------------------
# Auth & system telemetry helpers
# ---------------------------------------------------------------------------

def load_router_api_key() -> str:
    """Read the infer router API key via ~/.omp/agent/models.yml."""
    cfg = yaml.safe_load(MODELS_YML.read_text(encoding='utf-8'))
    raw = cfg['providers'][os.environ.get('INFER_OMP_PROVIDER', 'infer')]['apiKey']
    if not isinstance(raw, str) or not raw.strip():
        raise RuntimeError('infer apiKey missing in models.yml')
    raw = raw.strip()
    if raw.startswith('!'):
        key = subprocess.check_output(shlex.split(raw[1:]), text=True, timeout=10).strip()
    else:
        key = raw
    if not key:
        raise RuntimeError('Resolved router API key is empty')
    return key


def read_gpu_mem() -> tuple[int, int]:
    """Return (free_mib, used_mib) from nvidia-smi."""
    out = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free,memory.used', '--format=csv,noheader,nounits'],
        text=True,
        timeout=5,
    ).strip().splitlines()[0]
    free_s, used_s = [p.strip() for p in out.split(',')]
    return int(free_s), int(used_s)


def read_host_mem() -> dict[str, float]:
    """Return MemAvailable (GiB), MemFree (GiB), SwapUsed (MiB) from /proc/meminfo."""
    vals: dict[str, int] = {}
    with open('/proc/meminfo', 'r', encoding='utf-8') as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                vals[parts[0].rstrip(':')] = int(parts[1])  # KiB
    avail_gib = vals.get('MemAvailable', 0) / (1024 * 1024)
    free_gib = vals.get('MemFree', 0) / (1024 * 1024)
    swap_total = vals.get('SwapTotal', 0)
    swap_free = vals.get('SwapFree', 0)
    swap_used_mib = max(0, swap_total - swap_free) / 1024.0
    return {
        'ram_avail_gib': round(avail_gib, 3),
        'ram_free_gib': round(free_gib, 3),
        'host_swap_used_mib': round(swap_used_mib, 1),
    }


def cgroup_swap_bytes() -> int:
    try:
        cg = subprocess.check_output(
            ['systemctl', '--user', 'show', 'picker-local.service', '-p', 'ControlGroup', '--value'],
            text=True,
            timeout=5,
        ).strip()
        if not cg:
            return 0
        return int((Path('/sys/fs/cgroup' + cg) / 'memory.swap.current').read_text().strip())
    except Exception:
        return 0


class ResourceMonitor:
    """Background sampler tracking min free VRAM, min avail/free RAM, and max swap."""

    def __init__(self, interval_s: float = 0.3):
        self.interval_s = interval_s
        self.stop = threading.Event()
        self.min_vram_free_mib = 999999
        self.max_vram_used_mib = 0
        self.min_ram_avail_gib = 999999.0
        self.min_ram_free_gib = 999999.0
        self.max_host_swap_used_mib = 0.0
        self.max_cgroup_swap_bytes = 0
        self.samples = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def sample_once(self) -> None:
        vfree, vused = read_gpu_mem()
        hmem = read_host_mem()
        cswap = cgroup_swap_bytes()
        self.min_vram_free_mib = min(self.min_vram_free_mib, vfree)
        self.max_vram_used_mib = max(self.max_vram_used_mib, vused)
        self.min_ram_avail_gib = min(self.min_ram_avail_gib, hmem['ram_avail_gib'])
        self.min_ram_free_gib = min(self.min_ram_free_gib, hmem['ram_free_gib'])
        self.max_host_swap_used_mib = max(self.max_host_swap_used_mib, hmem['host_swap_used_mib'])
        self.max_cgroup_swap_bytes = max(self.max_cgroup_swap_bytes, cswap)
        self.samples += 1

    def _loop(self) -> None:
        while not self.stop.is_set():
            try:
                self.sample_once()
            except Exception:
                pass
            self.stop.wait(self.interval_s)

    def __enter__(self) -> 'ResourceMonitor':
        try:
            self.sample_once()
        except Exception:
            pass
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.stop.set()
        self._thread.join(timeout=3)

    def summary(self) -> dict[str, Any]:
        return {
            'min_vram_free_mib': self.min_vram_free_mib,
            'max_vram_used_mib': self.max_vram_used_mib,
            'min_ram_avail_gib': round(self.min_ram_avail_gib, 2),
            'min_ram_free_gib': round(self.min_ram_free_gib, 2),
            'max_host_swap_used_mib': round(self.max_host_swap_used_mib, 1),
            'max_cgroup_swap_bytes': self.max_cgroup_swap_bytes,
            'samples': self.samples,
        }


def switch_local(model: str, log_dir: Path) -> float:
    for attempt in range(3):
        stamp = str(time.monotonic_ns())
        env = dict(os.environ, PICKER_SELECTION_NS=stamp)
        env.pop('QWEN4_TRIAL_ARM', None)
        env.pop('QWEN4_STRATA_ARM', None)
        logf = log_dir / f'switch-{model}-{stamp}.log'
        t0 = time.monotonic()
        with logf.open('xb') as log:
            p = subprocess.run(
                [
                    'flock', '-xn', '--close', str(SWITCH_LOCK),
                    str(APP / 'scripts/switch-engine.sh'), '--switch-lease', 'local', model,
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
        if attempt < 2 and '"phase": "picker-monitor"' in txt and '"status": "incomplete_observation"' in txt:
            time.sleep(1.5)
            continue
        raise RuntimeError(f'switch to {model} failed rc={p.returncode}:\n{txt[-1200:]}')
    raise RuntimeError(f'switch to {model} exhausted retries')


def get_slots(api_key: str) -> list[dict[str, Any]]:
    with closing(http.client.HTTPConnection(ROUTER_HOST, UPSTREAM_PORT, timeout=10)) as conn:
        conn.request('GET', '/slots', headers={'Authorization': 'Bearer ' + api_key})
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f'/slots HTTP {resp.status}: {body[:200]!r}')
        return json.loads(body)


def sse_chat_router(
    api_key: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 320,
    temperature: float = 0.0,
    seed: int = 173,
    extra: dict[str, Any] | None = None,
    timeout: int = 300,
    barrier: threading.Barrier | None = None,
) -> dict[str, Any]:
    """Stream one chat completion via :8090 context-router with exact timestamps."""
    body: dict[str, Any] = {
        'model': MODEL,
        'messages': messages,
        'temperature': temperature,
        'seed': seed,
        'max_tokens': max_tokens,
        'stream': True,
        'stream_options': {'include_usage': True},
    }
    if extra:
        body.update(extra)
    payload = json.dumps(body).encode('utf-8')
    if barrier is not None:
        barrier.wait(timeout=60)
    t_start = time.monotonic()
    with closing(http.client.HTTPConnection(ROUTER_HOST, ROUTER_PORT, timeout=timeout)) as conn:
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
            raise RuntimeError(f'Router HTTP {resp.status}: {err[:400]}')
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        t_first_any: float | None = None
        t_first_content: float | None = None
        finish = usage = timings = None
        while True:
            line = resp.readline(131072)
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
                if delta.get('reasoning_content'):
                    reasoning_parts.append(delta['reasoning_content'])
                    if t_first_any is None:
                        t_first_any = now
                if delta.get('content'):
                    content_parts.append(delta['content'])
                    if t_first_any is None:
                        t_first_any = now
                    if t_first_content is None:
                        t_first_content = now
                if ch.get('finish_reason') is not None:
                    finish = ch['finish_reason']
        t_end = time.monotonic()

    if t_first_any is None:
        t_first_any = t_end
    if t_first_content is None:
        t_first_content = t_end

    wall_s = max(t_end - t_start, 1e-6)
    ttft_s = max(t_first_any - t_start, 1e-6)
    ttft_visible_s = max(t_first_content - t_start, 1e-6)
    decode_s = max(t_end - t_first_any, 1e-6)

    prompt_toks = int((usage or {}).get('prompt_tokens') or 0)
    cached_toks = int(((usage or {}).get('prompt_tokens_details') or {}).get('cached_tokens') or 0)
    comp_toks = int((usage or {}).get('completion_tokens') or 0)
    reas_toks = ((usage or {}).get('completion_tokens_details') or {}).get('reasoning_tokens')

    wall_decode_tps = ((comp_toks - 1) / decode_s) if comp_toks > 1 else (comp_toks / wall_s)
    wall_prefill_tps = (prompt_toks / ttft_s) if prompt_toks else 0.0
    content_str = ''.join(content_parts)
    reasoning_str = ''.join(reasoning_parts)

    out: dict[str, Any] = {
        'content': content_str,
        'reasoning': reasoning_str,
        'reasoning_chars': len(reasoning_str),
        'content_chars': len(content_str),
        'finish': finish,
        'prompt_tokens': prompt_toks,
        'cached_tokens': cached_toks,
        'completion_tokens': comp_toks,
        'reasoning_tokens': reas_toks,
        't_start': t_start,
        't_first_any': t_first_any,
        't_first_content': t_first_content,
        't_end': t_end,
        'wall_s': round(wall_s, 4),
        'ttft_s': round(ttft_s, 4),
        'ttft_visible_s': round(ttft_visible_s, 4),
        'decode_s': round(decode_s, 4),
        'wall_decode_tps': round(wall_decode_tps, 2),
        'wall_prefill_tps': round(wall_prefill_tps, 2),
    }
    if timings and timings.get('predicted_per_second'):
        out['engine_decode_tps'] = round(float(timings['predicted_per_second']), 2)
    if timings and timings.get('prompt_per_second'):
        out['engine_prefill_tps'] = round(float(timings['prompt_per_second']), 2)
    return out


def effort_extra(tier: str, *, cache_prompt: bool = False) -> dict[str, Any]:
    base: dict[str, Any] = {'cache_prompt': cache_prompt}
    if tier == 'off':
        base['chat_template_kwargs'] = {'enable_thinking': False}
    else:
        base['reasoning_effort'] = tier
    return base


# ---------------------------------------------------------------------------
# Code extraction & grading helpers
# ---------------------------------------------------------------------------

def extract_python_code(text: str) -> str:
    """Extract the largest python fenced block, or raw text if unfenced."""
    blocks = re.findall(r'```(?:python|py)?\s*\n(.*?)```', text, flags=re.S | re.I)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def extract_json_object(text: str) -> tuple[dict[str, Any] | None, bool, bool]:
    """Return (parsed_dict_or_None, strict_raw_valid, fenced_or_raw_valid)."""
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj, True, True
    except Exception:
        pass
    # Try stripping markdown code fence
    m = re.search(r'```(?:json)?\s*\n(.*?)```', s, flags=re.S | re.I)
    if m:
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj, False, True
        except Exception:
            pass
    # Try outer brace slice as fallback (not counted as strict or clean fenced)
    i, j = s.find('{'), s.rfind('}')
    if i != -1 and j > i:
        try:
            obj = json.loads(s[i:j + 1])
            if isinstance(obj, dict):
                return obj, False, False
        except Exception:
            pass
    return None, False, False


def run_python_grader(code: str, test_harness: str, timeout_s: int = 15) -> tuple[bool, str]:
    """Run extracted code + unit tests in an isolated python3 subprocess."""
    script = code + '\n\n' + test_harness + '\n'
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False, encoding='utf-8') as tf:
        tf.write(script)
        tf_path = tf.name
    try:
        p = subprocess.run(
            [sys.executable, '-I', tf_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if p.returncode == 0:
            return True, p.stdout.strip()[-300:]
        err = (p.stderr or p.stdout).strip()[-400:]
        return False, f'rc={p.returncode}: {err}'
    except subprocess.TimeoutExpired:
        return False, f'timeout after {timeout_s}s'
    finally:
        try:
            os.unlink(tf_path)
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Exp 1: Parallel Scaling & Oversubscription (N = 1, 2, 4, 6, 8)
# ---------------------------------------------------------------------------

EXP1_PROMPTS = [
    'Write a complete, well-typed Python implementation of a Trie supporting insert, search, starts_with, delete, and autocomplete(prefix, limit). Include concise docstrings and handle edge cases cleanly.',
    'Write a complete, well-typed Python implementation of a Disjoint Set Union (Union-Find) with path compression, union by rank, component_size(x), and connected_components(). Include docstrings.',
    'Write a complete, well-typed Python implementation of a Binary Min-Heap priority queue supporting push, pop, peek, decrease_key, and heapify(items) without using heapq. Include docstrings.',
    'Write a complete, well-typed Python implementation of a MergedIntervalSet supporting add_interval(start, end), remove_interval(start, end), query_point(x), and total_covered_length(). Include docstrings.',
    'Write a complete, well-typed Python implementation of a SlidingWindowLogRateLimiter and TokenBucketRateLimiter with injectable clock, try_acquire, and time_until_available. Include docstrings.',
    'Write a complete, well-typed Python implementation of a DirectedGraph supporting add_edge, topological_sort (Kahn algorithm), has_cycle, and shortest_path_dag(src). Include docstrings.',
    'Write a complete, well-typed Python implementation of a FenwickTree (Binary Indexed Tree) supporting update(idx, delta), prefix_sum(idx), range_sum(l, r), and lower_bound(target). Include docstrings.',
    'Write a complete, well-typed Python implementation of a bounded CircularRingBuffer supporting push, pop, peek, drain(n), resize(new_cap), and iteration. Include docstrings.',
]


def run_exp1(api_key: str) -> dict[str, Any]:
    print('\n=== EXP 1: Parallel Scaling & Oversubscription (N=1,2,4,6,8) ===', flush=True)
    sweep: list[dict[str, Any]] = []
    for n in [1, 2, 4, 6, 8]:
        prompts = EXP1_PROMPTS[:n]
        bar = threading.Barrier(n)
        with ResourceMonitor(0.2) as mon:
            def worker(idx: int, prompt: str) -> dict[str, Any]:
                r = sse_chat_router(
                    api_key,
                    [
                        {'role': 'system', 'content': 'You are a concise senior Python engineer. Provide complete Python code.'},
                        {'role': 'user', 'content': prompt},
                    ],
                    max_tokens=320,
                    seed=173 + idx,
                    extra=effort_extra('low', cache_prompt=False),
                    timeout=180,
                    barrier=bar,
                )
                return {
                    'idx': idx,
                    'prompt_tokens': r['prompt_tokens'],
                    'completion_tokens': r['completion_tokens'],
                    'finish': r['finish'],
                    'ttft_s': r['ttft_s'],
                    'ttft_visible_s': r['ttft_visible_s'],
                    'wall_s': r['wall_s'],
                    'decode_s': r['decode_s'],
                    'wall_decode_tps': r['wall_decode_tps'],
                    'engine_decode_tps': r.get('engine_decode_tps'),
                    't_start': r['t_start'],
                    't_first_any': r['t_first_any'],
                    't_end': r['t_end'],
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
                futs = [ex.submit(worker, i, p) for i, p in enumerate(prompts)]
                reqs = [f.result() for f in futs]

        t0 = min(r['t_start'] for r in reqs)
        t_first_min = min(r['t_first_any'] for r in reqs)
        t_end_max = max(r['t_end'] for r in reqs)
        total_wall_s = max(t_end_max - t0, 1e-6)
        decode_window_s = max(t_end_max - t_first_min, 1e-6)
        total_comp = sum(r['completion_tokens'] for r in reqs)

        wall_agg_tps = total_comp / total_wall_s
        decode_window_agg_tps = total_comp / decode_window_s
        per_agent_tps = [r['wall_decode_tps'] for r in reqs]
        eng_tps = [r['engine_decode_tps'] for r in reqs if r.get('engine_decode_tps') is not None]
        ttfts_sorted = sorted(r['ttft_s'] for r in reqs)
        admitted_ttfts = ttfts_sorted[:min(n, 4)]
        queued_ttfts = ttfts_sorted[4:] if n > 4 else []

        # Strip raw monotonic timestamps from saved per-req rows
        clean_reqs = [
            {k: v for k, v in r.items() if k not in ('t_start', 't_first_any', 't_end')}
            for r in reqs
        ]

        row = {
            'N': n,
            'total_wall_s': round(total_wall_s, 3),
            'sum_completion_tokens': total_comp,
            'wall_agg_tps': round(wall_agg_tps, 2),
            'decode_window_agg_tps': round(decode_window_agg_tps, 2),
            'per_agent_decode_tps': {
                'min': round(min(per_agent_tps), 2),
                'median': round(statistics.median(per_agent_tps), 2),
                'max': round(max(per_agent_tps), 2),
            },
            'engine_decode_tps_median': round(statistics.median(eng_tps), 2) if eng_tps else None,
            'ttfts_sorted_s': [round(x, 3) for x in ttfts_sorted],
            'admitted_slots_1_4_ttft_median_s': round(statistics.median(admitted_ttfts), 3),
            'queued_slots_5_plus_ttft_median_s': round(statistics.median(queued_ttfts), 3) if queued_ttfts else None,
            'resources': mon.summary(),
            'all_ok': all(r['completion_tokens'] > 0 for r in reqs),
            'requests': clean_reqs,
        }
        sweep.append(row)
        print(
            f"  N={n}: wall={row['total_wall_s']}s | wall_agg={row['wall_agg_tps']} tok/s | "
            f"dec_win_agg={row['decode_window_agg_tps']} tok/s | "
            f"per_agent med={row['per_agent_decode_tps']['median']} tok/s | "
            f"TTFTs={row['ttfts_sorted_s']} | minVRAM={row['resources']['min_vram_free_mib']} MiB",
            flush=True,
        )
    return {'sweep': sweep}


# ---------------------------------------------------------------------------
# Exp 2: Real SWE Quality x Effort Tiers (off, low, high, xhigh) under 4x load
# ---------------------------------------------------------------------------

TASK_A_PROMPT = textwrap.dedent("""\
Fix ALL concurrency and correctness bugs in the Python `TokenBucketLimiter` below.

Buggy implementation:
```python
import time

class TokenBucketLimiter:
    def __init__(self, capacity: float, refill_rate: float, clock=time.monotonic):
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.clock = clock
        self.tokens = float(capacity)
        self.last_ts = self.clock()

    def _refill(self):
        now = self.clock()
        elapsed = now - self.last_ts
        self.tokens += elapsed * self.refill_rate
        self.last_ts = now

    def try_acquire(self, cost: float = 1.0) -> bool:
        self._refill()
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False

    def available(self) -> float:
        self._refill()
        return self.tokens
```

Requirements for the fixed `TokenBucketLimiter`:
1. Must be completely thread-safe using a lock so concurrent threads calling `try_acquire` and `available` can never over-acquire tokens or observe negative token counts.
2. Validate constructor args: raise `ValueError` if `capacity <= 0` or `refill_rate < 0`.
3. Validate `try_acquire(cost=1.0)`: raise `ValueError` if `cost <= 0`. If `cost > self.capacity`, return `False` without modifying tokens.
4. Refill must never decrease tokens if the clock moves backwards (`elapsed = max(0.0, now - self.last_ts)`), must not overwrite `last_ts` backward, and must cap `self.tokens` at `self.capacity`.
5. Keep the exact signature `TokenBucketLimiter(capacity: float, refill_rate: float, clock=time.monotonic)` with methods `try_acquire(self, cost: float = 1.0) -> bool` and `available(self) -> float`.

Return ONLY a single ```python ... ``` code block containing the complete fixed class.
""")

TASK_A_TESTS = textwrap.dedent("""\
import threading

class FakeClock:
    def __init__(self, t=100.0):
        self.t = float(t)
    def __call__(self):
        return self.t

# 1. Validation
for bad_args in [(0, 1.0), (-5, 1.0), (10, -0.1)]:
    try:
        TokenBucketLimiter(*bad_args)
        raise AssertionError(f"Expected ValueError for {bad_args}")
    except ValueError:
        pass

clk = FakeClock(100.0)
lim = TokenBucketLimiter(10.0, 2.0, clock=clk)
try:
    lim.try_acquire(0)
    raise AssertionError("Expected ValueError for cost=0")
except ValueError:
    pass
try:
    lim.try_acquire(-1.0)
    raise AssertionError("Expected ValueError for cost=-1")
except ValueError:
    pass

# 2. Capacity cap & backward clock
clk.t = 200.0
assert abs(lim.available() - 10.0) < 1e-6, f"cap failed: {lim.available()}"
assert lim.try_acquire(6.0) is True
assert abs(lim.available() - 4.0) < 1e-6
clk.t = 150.0  # clock moved backwards!
assert abs(lim.available() - 4.0) < 1e-6, f"backward clock corrupted tokens: {lim.available()}"
clk.t = 201.5  # +1.5s from 200.0 -> +3.0 tokens -> 7.0
assert abs(lim.available() - 7.0) < 1e-6, f"refill after backward clock wrong: {lim.available()}"
assert lim.try_acquire(8.0) is False
assert lim.try_acquire(11.0) is False
assert abs(lim.available() - 7.0) < 1e-6
assert lim.try_acquire(7.0) is True
assert abs(lim.available() - 0.0) < 1e-6

# 3. Multi-threaded race stress test (5 rounds x 16 threads x 20 calls)
for round_idx in range(5):
    frozen = FakeClock(500.0)
    bucket = TokenBucketLimiter(50.0, 0.0, clock=frozen)
    n_threads = 16
    bar = threading.Barrier(n_threads)
    counts = [0] * n_threads
    def worker(tid):
        bar.wait()
        c = 0
        for _ in range(20):
            if bucket.try_acquire(1.0):
                c += 1
        counts[tid] = c
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads: t.start()
    for t in threads: t.join()
    total = sum(counts)
    assert total == 50, f"Round {round_idx}: race condition! granted {total} != 50"
    assert bucket.available() == 0.0, f"Round {round_idx}: leftover {bucket.available()}"

print("TASK_A_ALL_PASSED")
""")

TASK_B_PROMPT = textwrap.dedent("""\
Implement a Python class `TTLCache` with O(1) LRU eviction and per-key TTL expiration.

Exact specification:
- Constructor: `TTLCache(capacity: int, clock=time.monotonic)`
  - Raise `ValueError` if `capacity < 0`.
- `put(self, key, value, ttl: float) -> None`:
  - If `capacity == 0`: do nothing.
  - If `ttl <= 0`: remove `key` if present and do not store it.
  - Otherwise store/update `key` with value `value` and expiration `expires_at = self.clock() + ttl`, marking `key` as most-recently-used.
  - If inserting a new key when the cache is already at `capacity`, first remove expired entries if any (or evict least-recently-used entry so size stays `<= capacity`). Note: `get` and `put` must remain O(1) amortized (use `collections.OrderedDict`; do NOT scan the entire dict on every `get` or non-full `put`).
- `get(self, key, default=None)`:
  - If `key` is missing, return `default`.
  - If `self.clock() >= expires_at`, delete `key` and return `default`.
  - Otherwise mark `key` as most-recently-used and return its value.
- `delete(self, key) -> bool`:
  - Remove `key` if present. Return `True` ONLY if `key` existed and was NOT expired (`self.clock() < expires_at`); return `False` otherwise.
- `purge(self) -> int`:
  - Remove all expired entries (`self.clock() >= expires_at`) and return the count of removed entries.
- `__len__(self) -> int`:
  - Return the number of currently unexpired entries in the cache.

Return ONLY a single ```python ... ``` code block containing the complete `TTLCache` implementation.
""")

TASK_B_TESTS = textwrap.dedent("""\
import time

class FakeClock:
    def __init__(self, t=0.0):
        self.t = float(t)
    def __call__(self):
        return self.t

# 1. Invalid capacity
try:
    TTLCache(-1)
    raise AssertionError("Expected ValueError for capacity=-1")
except ValueError:
    pass

# 2. Zero capacity
clk = FakeClock(0.0)
c0 = TTLCache(0, clock=clk)
c0.put('a', 1, 10.0)
assert c0.get('a', 'MISS') == 'MISS'
assert len(c0) == 0

# 3. Basic put/get & custom default
c = TTLCache(2, clock=clk)
assert c.get('missing', 'D') == 'D'
c.put('a', 1, 10.0)
c.put('b', 2, 10.0)
assert len(c) == 2
assert c.get('a') == 1  # 'a' is now MRU, 'b' is LRU

# 4. LRU eviction
c.put('c', 3, 10.0)  # evicts 'b'
assert c.get('b') is None
assert c.get('a') == 1
assert c.get('c') == 3

# 5. Update existing key refreshes value, TTL, recency
clk.t = 5.0
c.put('a', 100, 20.0)  # expires at 25.0, 'a' MRU, 'c' LRU (expires at 10.0)
assert len(c) == 2
assert c.get('a') == 100

# 6. Exact expiration boundary (now == expires_at -> expired)
clk.t = 10.0
assert c.get('c', 'EXPIRED') == 'EXPIRED'
assert len(c) == 1
assert c.get('a') == 100

# 7. ttl <= 0 removes existing key & doesn't store
c.put('a', 999, 0.0)
assert c.get('a') is None
assert len(c) == 0
c.put('x', 42, -5.0)
assert c.get('x') is None

# 8. delete() unexpired vs expired vs missing
clk.t = 20.0
c.put('k1', 'v1', 5.0)  # exp 25
c.put('k2', 'v2', 2.0)  # exp 22
assert c.delete('missing') is False
clk.t = 23.0
assert c.delete('k2') is False  # expired!
assert c.delete('k1') is True   # unexpired!
assert c.delete('k1') is False  # already deleted

# 9. purge() & __len__()
clk.t = 30.0
c3 = TTLCache(5, clock=clk)
c3.put('p1', 1, 5.0)   # exp 35
c3.put('p2', 2, 10.0)  # exp 40
c3.put('p3', 3, 15.0)  # exp 45
clk.t = 40.0
assert len(c3) == 1    # only p3 unexpired
removed = c3.purge()
assert removed == 2, f"Expected purge=2, got {removed}"
assert c3.purge() == 0
assert c3.get('p3') == 3

# 10. Re-inserting an expired key
c3.put('p1', 11, 10.0)
assert c3.get('p1') == 11

# 11. capacity=1 edge case
c1 = TTLCache(1, clock=clk)
c1.put('a', 1, 5.0)
c1.put('b', 2, 5.0)
assert c1.get('a') is None and c1.get('b') == 2

# 12. Performance O(1) check: 10,000 put/get ops on capacity=1000 < 0.8s
t0 = time.monotonic()
cp = TTLCache(1000, clock=clk)
for i in range(10000):
    cp.put(i, i * 2, 60.0)
    if i % 2 == 0:
        assert cp.get(i) == i * 2
dt = time.monotonic() - t0
assert dt < 0.8, f"Too slow for O(1): {dt:.3f}s"

print(f"TASK_B_ALL_PASSED ({dt:.3f}s)")
""")

TASK_C_CODE = textwrap.dedent("""\
01: import os
02: import sqlite3
03: from flask import Flask, request, jsonify, abort
04:
05: app = Flask(__name__)
06: EXPORT_DIR = "/var/app/exports"
07: ADMIN_API_TOKEN = os.environ.get("ADMIN_API_TOKEN", "")
08:
09: def get_db():
10:     return sqlite3.connect("/var/app/data.db")
11:
12: @app.route("/api/user")
13: def lookup_user():
14:     username = request.args.get("username", "")
15:     conn = get_db()
16:     cur = conn.cursor()
17:     cur.execute(f"SELECT id, email FROM users WHERE username = '{username}'")
18:     row = cur.fetchone()
19:     return jsonify({"user": row})
20:
21: @app.route("/api/export")
22: def download_export():
23:     filename = request.args.get("file", "")
24:     target = os.path.join(EXPORT_DIR, filename)
25:     with open(target, "r", encoding="utf-8") as fh:
26:         return fh.read(), 200
27:
28: @app.route("/api/admin/metrics")
29: def admin_metrics():
30:     provided_token = request.headers.get("X-Admin-Token", "")
31:     if not ADMIN_API_TOKEN or provided_token != ADMIN_API_TOKEN:
32:         abort(403)
33:     return jsonify({"status": "ok"})
34:
35: # End of handler
""")

TASK_C_PROMPT = textwrap.dedent(f"""\
Audit the following 35-line Python web handler for security vulnerabilities.
There are 3 specific security vulnerabilities in this file.

```python
{TASK_C_CODE.rstrip()}
```

Return ONLY a valid raw JSON object (no markdown fences, no commentary) matching this exact schema:
{{
  "vulnerabilities": [
    {{
      "id": "<short_snake_case_identifier>",
      "line": <integer_line_number>,
      "severity": "<critical|high|medium|low>",
      "fix": "<concise concrete code fix>"
    }}
  ]
}}
""")


def grade_task_c(content: str) -> tuple[bool, dict[str, Any]]:
    obj, strict_raw, fenced_ok = extract_json_object(content)
    if not obj or not isinstance(obj.get('vulnerabilities'), list):
        return False, {'json_valid': False, 'strict_raw': strict_raw, 'fenced_ok': fenced_ok, 'reason': 'invalid JSON or missing vulnerabilities list'}
    vulns = obj['vulnerabilities']
    schema_ok = (
        len(vulns) >= 3
        and all(
            isinstance(v, dict)
            and isinstance(v.get('id'), str) and v['id'].strip()
            and isinstance(v.get('line'), int)
            and isinstance(v.get('severity'), str) and v['severity'].strip()
            and isinstance(v.get('fix'), str) and v['fix'].strip()
            for v in vulns
        )
    )
    found_sql = found_path = found_timing = False
    for v in vulns:
        if not isinstance(v, dict):
            continue
        blob = f"{v.get('id', '')} {v.get('fix', '')}".lower()
        line = v.get('line', -1)
        if isinstance(line, int) and 14 <= line <= 19 and ('sql' in blob or 'param' in blob or 'placeholder' in blob or 'inject' in blob):
            found_sql = True
        if isinstance(line, int) and 23 <= line <= 26 and ('path' in blob or 'travers' in blob or 'realpath' in blob or 'resolve' in blob or 'commonpath' in blob or 'directory' in blob or 'basename' in blob):
            found_path = True
        if isinstance(line, int) and 29 <= line <= 33 and ('timing' in blob or 'compare_digest' in blob or 'constant' in blob or 'hmac' in blob or 'secrets' in blob):
            found_timing = True
    passed = schema_ok and found_sql and found_path and found_timing
    return passed, {
        'json_valid': True,
        'strict_raw': strict_raw,
        'fenced_ok': fenced_ok,
        'schema_ok': schema_ok,
        'count': len(vulns),
        'found_sql': found_sql,
        'found_path': found_path,
        'found_timing': found_timing,
    }


TASK_D_PROMPT = textwrap.dedent("""\
Solve this two-part scheduling & state-machine problem.

Part 1 — Unique Execution Order:
Six jobs (A, B, C, D, E, F) must execute sequentially in positions 1 through 6 (one job per position) subject to ALL five constraints:
1. B runs immediately after D (pos(B) = pos(D) + 1).
2. Exactly 2 jobs run between A and C, with A before C (pos(C) - pos(A) = 3).
3. F runs immediately before A (pos(F) = pos(A) - 1).
4. E runs after B (pos(E) > pos(B)).
5. D is NOT at position 1.

Part 2 — State Machine Trace:
Start with integers `x = 11`, `y = 5`. Execute the six jobs in the unique order from Part 1.
For each job, execute its two Python statements in order from top to bottom (note: job C uses a Python simultaneous tuple assignment):
- Job A:
  `x = x * 2 - y`
  `y = y + 3`
- Job B:
  `x = (x // 2 + 7) if (x % 2 == 0) else (x + y)`
  `y = y * 2 - 1`
- Job C:
  `x, y = y + 9, x - 4`
- Job D:
  `x = x + 6`
  `y = y + (x % 5)`
- Job E:
  `x = x - y`
  `y = y + 4`
- Job F:
  `x = x + 3`
  `y = y * 2`

Return ONLY a valid raw JSON object (no markdown fences, no prose) with the exact final order string and final integer values of `x` and `y`:
{"order": "XXXXXX", "x": 0, "y": 0}
""")


def grade_task_d(content: str) -> tuple[bool, dict[str, Any]]:
    obj, strict_raw, fenced_ok = extract_json_object(content)
    if not obj:
        return False, {'json_valid': False, 'raw_preview': content.strip()[:160]}
    order = str(obj.get('order', '')).replace(',', '').replace(' ', '').replace('-', '').upper()
    x_val = obj.get('x')
    y_val = obj.get('y')
    order_ok = (order == 'FADBCE')
    xy_ok = (x_val == 27 and y_val == 19)
    return (order_ok and xy_ok), {
        'json_valid': True,
        'strict_raw': strict_raw,
        'got_order': order,
        'got_x': x_val,
        'got_y': y_val,
        'order_ok': order_ok,
        'xy_ok': xy_ok,
    }


def run_exp2(api_key: str) -> dict[str, Any]:
    print('\n=== EXP 2: Real SWE Quality x Effort Tiers (off, low, high, xhigh) under 4x Parallel Load ===', flush=True)
    tiers_out: list[dict[str, Any]] = []
    tasks = [
        ('Task_A_Concurrency', TASK_A_PROMPT),
        ('Task_B_TTLCache', TASK_B_PROMPT),
        ('Task_C_SecurityJSON', TASK_C_PROMPT),
        ('Task_D_StateMachine', TASK_D_PROMPT),
    ]
    for tier in ['off', 'low', 'high', 'xhigh']:
        max_toks = 4096 if tier in ('off', 'low') else 8192
        bar = threading.Barrier(4)
        with ResourceMonitor(0.25) as mon:
            def run_task(name: str, prompt: str, idx: int) -> dict[str, Any]:
                r = sse_chat_router(
                    api_key,
                    [{'role': 'user', 'content': prompt}],
                    max_tokens=max_toks,
                    seed=211 + idx,
                    extra=effort_extra(tier, cache_prompt=False),
                    timeout=300,
                    barrier=bar,
                )
                if name == 'Task_A_Concurrency':
                    code = extract_python_code(r['content'])
                    passed, detail = run_python_grader(code, TASK_A_TESTS)
                    grade_info: Any = detail
                elif name == 'Task_B_TTLCache':
                    code = extract_python_code(r['content'])
                    passed, detail = run_python_grader(code, TASK_B_TESTS)
                    grade_info = detail
                elif name == 'Task_C_SecurityJSON':
                    passed, grade_info = grade_task_c(r['content'])
                else:
                    passed, grade_info = grade_task_d(r['content'])
                return {
                    'task': name,
                    'passed': passed,
                    'grade_detail': grade_info,
                    'finish': r['finish'],
                    'prompt_tokens': r['prompt_tokens'],
                    'completion_tokens': r['completion_tokens'],
                    'reasoning_tokens': r['reasoning_tokens'],
                    'reasoning_chars': r['reasoning_chars'],
                    'content_chars': r['content_chars'],
                    'ttft_s': r['ttft_s'],
                    'ttft_visible_s': r['ttft_visible_s'],
                    'wall_s': r['wall_s'],
                    'wall_decode_tps': r['wall_decode_tps'],
                    'engine_decode_tps': r.get('engine_decode_tps'),
                    't_start': r['t_start'],
                    't_end': r['t_end'],
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(run_task, n, p, i) for i, (n, p) in enumerate(tasks)]
                results = [f.result() for f in futs]

        t0 = min(r['t_start'] for r in results)
        t_end_max = max(r['t_end'] for r in results)
        wall_all_s = max(t_end_max - t0, 1e-6)
        sum_comp = sum(r['completion_tokens'] for r in results)
        sum_reas_chars = sum(r['reasoning_chars'] for r in results)
        pass_count = sum(1 for r in results if r['passed'])
        agg_tps = sum_comp / wall_all_s

        clean_tasks = [{k: v for k, v in r.items() if k not in ('t_start', 't_end')} for r in results]
        row = {
            'tier': tier,
            'pass_count': pass_count,
            'total_tasks': 4,
            'wall_all_s': round(wall_all_s, 3),
            'sum_completion_tokens': sum_comp,
            'sum_reasoning_chars': sum_reas_chars,
            'wall_agg_tps': round(agg_tps, 2),
            'resources': mon.summary(),
            'tasks': clean_tasks,
        }
        tiers_out.append(row)
        task_str = ', '.join(f"{t['task'].split('_')[1]}={'PASS' if t['passed'] else 'FAIL'}" for t in clean_tasks)
        print(
            f"  tier={tier:5s}: {pass_count}/4 ({task_str}) | wall={row['wall_all_s']}s | "
            f"comp_toks={sum_comp} | reas_chars={sum_reas_chars} | agg={row['wall_agg_tps']} tok/s | "
            f"minVRAM={row['resources']['min_vram_free_mib']} MiB",
            flush=True,
        )
    return {'tiers': tiers_out}


# ---------------------------------------------------------------------------
# Exp 3: Prefix Caching & Multi-Turn Slot Retention (4 agents vs 6 agents)
# ---------------------------------------------------------------------------

def build_shared_codebase_system(session_tag: str, target_tokens: int = 4096) -> str:
    """Build a realistic ~4K-token coding system prompt + codebase summary."""
    header = textwrap.dedent(f"""\
    # Strata Runtime Engineering Guide [session={session_tag}]
    You are a senior systems engineer reviewing the Strata distributed inference platform.
    Answer concisely and cite the exact subsystem IDs when answering questions.

    ## Core Subsystems Directory
    - SUBSYS_AUTH_01: Handles mTLS client certificate pinning, bearer token verification, and constant-time HMAC checks.
    - SUBSYS_SCHED_02: Manages 4-slot continuous batching, priority admission queues, and speculative token verification.
    - SUBSYS_KV_03: Controls hybrid VRAM/host-RAM KV cache residency (--kv-resident 16384, k8v4 quantization).
    - SUBSYS_TELEM_04: Exports monotonic latency histograms, per-slot TTFT, and GPU VRAM floor watchdogs.

    ## Detailed Architecture & Module Specifications
    """)
    entries = []
    idx = 0
    # ~58 Qwen tokens per entry -> ~4,096 tokens
    n_entries = max(20, (target_tokens - 180) // 58)
    subsystems = ['SUBSYS_AUTH_01', 'SUBSYS_SCHED_02', 'SUBSYS_KV_03', 'SUBSYS_TELEM_04']
    for i in range(n_entries):
        sub = subsystems[i % 4]
        entries.append(
            f"Module M{i:03d} ({sub}): maintains ring buffer capacity={64 + (i % 8) * 16}, "
            f"timeout_ms={150 + (i % 5) * 50}, retry_limit={2 + (i % 3)}, "
            f"invariant='never block event loop during KV spill or slot handoff; emit metric m_{i:03d}_ok'.\n"
        )
        idx += 1
    return header + ''.join(entries)


def build_unique_agent_context(agent_id: int, session_tag: str, target_tokens: int = 6144) -> str:
    """Build a unique ~6K-token conversation context per agent (no cross-agent prefix sharing)."""
    salt = secrets.token_hex(6)
    header = (
        f"# Unique Service Dossier — Agent {agent_id} [tag={session_tag}, salt={salt}]\n"
        f"Primary owner code: OWNER_{agent_id}_{salt[:6].upper()}.\n"
        f"Service cluster: cluster-west-{agent_id}, max_inflight={32 + agent_id * 8}.\n\n"
    )
    # ~41 Qwen tokens per line -> ~6,144 tokens
    n_lines = max(40, (target_tokens - 80) // 41)
    lines = [
        f"agent={agent_id} salt={salt} rev={j:04d} event=heartbeat_check shard={j % 16} "
        f"latency_ms={12 + (j + agent_id) % 40} queue_depth={(j * 3 + agent_id) % 9} status=healthy\n"
        for j in range(n_lines)
    ]
    return header + ''.join(lines)


def run_exp3(api_key: str) -> dict[str, Any]:
    print('\n=== EXP 3: Prefix Caching & Multi-Turn Slot Retention (3a: 4x3 turns, 3b: 6x2 oversubscribed) ===', flush=True)
    session_tag = secrets.token_hex(4)

    # --- 3a: 4 parallel agents, 3 turns each, shared ~4K system prompt ---
    shared_sys = build_shared_codebase_system(session_tag, target_tokens=4096)
    agent_turns = [
        [
            'Summarize the responsibility of SUBSYS_AUTH_01 and cite Module M000 parameters.',
            'How does Module M004 extend SUBSYS_AUTH_01? Reply in two sentences.',
            'What invariant do all SUBSYS_AUTH_01 modules share? Reply in one sentence.',
        ],
        [
            'Summarize the responsibility of SUBSYS_SCHED_02 and cite Module M001 parameters.',
            'How does Module M005 extend SUBSYS_SCHED_02? Reply in two sentences.',
            'What invariant do all SUBSYS_SCHED_02 modules share? Reply in one sentence.',
        ],
        [
            'Summarize the responsibility of SUBSYS_KV_03 and cite Module M002 parameters.',
            'How does Module M006 extend SUBSYS_KV_03? Reply in two sentences.',
            'What invariant do all SUBSYS_KV_03 modules share? Reply in one sentence.',
        ],
        [
            'Summarize the responsibility of SUBSYS_TELEM_04 and cite Module M003 parameters.',
            'How does Module M007 extend SUBSYS_TELEM_04? Reply in two sentences.',
            'What invariant do all SUBSYS_TELEM_04 modules share? Reply in one sentence.',
        ],
    ]

    convs_3a: list[list[dict[str, str]]] = [
        [{'role': 'system', 'content': shared_sys}] for _ in range(4)
    ]
    turns_3a_summary: list[dict[str, Any]] = []
    with ResourceMonitor(0.25) as mon_3a:
        for turn_idx in range(3):
            bar = threading.Barrier(4)
            def run_turn(aid: int) -> dict[str, Any]:
                convs_3a[aid].append({'role': 'user', 'content': agent_turns[aid][turn_idx]})
                r = sse_chat_router(
                    api_key,
                    convs_3a[aid],
                    max_tokens=160,
                    seed=300 + aid * 10 + turn_idx,
                    extra=effort_extra('low', cache_prompt=True),
                    timeout=180,
                    barrier=bar,
                )
                convs_3a[aid].append({'role': 'assistant', 'content': r['content']})
                hit_pct = round(100.0 * r['cached_tokens'] / max(r['prompt_tokens'], 1), 1)
                return {
                    'agent': aid,
                    'prompt_tokens': r['prompt_tokens'],
                    'cached_tokens': r['cached_tokens'],
                    'cache_hit_pct': hit_pct,
                    'completion_tokens': r['completion_tokens'],
                    'ttft_s': r['ttft_s'],
                    'wall_s': r['wall_s'],
                    'wall_decode_tps': r['wall_decode_tps'],
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                res = [f.result() for f in [ex.submit(run_turn, i) for i in range(4)]]

            ttfts = [r['ttft_s'] for r in res]
            cached_list = [r['cached_tokens'] for r in res]
            hit_pcts = [r['cache_hit_pct'] for r in res]
            t_row = {
                'turn': turn_idx + 1,
                'ttft_median_s': round(statistics.median(ttfts), 3),
                'ttft_min_s': round(min(ttfts), 3),
                'ttft_max_s': round(max(ttfts), 3),
                'prompt_tokens_mean': round(statistics.mean(r['prompt_tokens'] for r in res), 1),
                'cached_tokens_per_slot': cached_list,
                'cache_hit_pct_median': round(statistics.median(hit_pcts), 1),
                'agents': res,
            }
            turns_3a_summary.append(t_row)
            print(
                f"  3a Turn {turn_idx + 1}: median TTFT={t_row['ttft_median_s']}s "
                f"(min={t_row['ttft_min_s']}s, max={t_row['ttft_max_s']}s) | "
                f"cached={cached_list} | median hit={t_row['cache_hit_pct_median']}%",
                flush=True,
            )

    # --- 3b: 6 concurrent agents rotating over 4 slots, 2 turns each (~6K unique context each) ---
    convs_3b: list[list[dict[str, str]]] = []
    for aid in range(6):
        ctx = build_unique_agent_context(aid, session_tag, target_tokens=6144)
        convs_3b.append([{'role': 'system', 'content': ctx}])

    prompts_3b = [
        'State your agent ID, primary owner code, and service cluster in one sentence.',
        'Now confirm your max_inflight setting and summarize the shard range in one sentence.',
    ]
    turns_3b_summary: list[dict[str, Any]] = []
    with ResourceMonitor(0.25) as mon_3b:
        for turn_idx in range(2):
            bar = threading.Barrier(6)
            def run_turn_6(aid: int) -> dict[str, Any]:
                convs_3b[aid].append({'role': 'user', 'content': prompts_3b[turn_idx]})
                r = sse_chat_router(
                    api_key,
                    convs_3b[aid],
                    max_tokens=96,
                    seed=400 + aid * 10 + turn_idx,
                    extra=effort_extra('low', cache_prompt=True),
                    timeout=240,
                    barrier=bar,
                )
                convs_3b[aid].append({'role': 'assistant', 'content': r['content']})
                hit_pct = round(100.0 * r['cached_tokens'] / max(r['prompt_tokens'], 1), 1)
                return {
                    'agent': aid,
                    'prompt_tokens': r['prompt_tokens'],
                    'cached_tokens': r['cached_tokens'],
                    'cache_hit_pct': hit_pct,
                    'cache_hit': r['cached_tokens'] >= int(0.5 * r['prompt_tokens']),
                    'completion_tokens': r['completion_tokens'],
                    'ttft_s': r['ttft_s'],
                    'wall_s': r['wall_s'],
                }

            t_round0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                res = [f.result() for f in [ex.submit(run_turn_6, i) for i in range(6)]]
            round_wall = round(time.monotonic() - t_round0, 3)

            ttfts = [r['ttft_s'] for r in res]
            hits = sum(1 for r in res if r['cache_hit'])
            evictions = 6 - hits
            t_row = {
                'turn': turn_idx + 1,
                'round_wall_s': round_wall,
                'ttft_median_s': round(statistics.median(ttfts), 3),
                'ttft_sorted_s': [round(x, 3) for x in sorted(ttfts)],
                'prompt_tokens_mean': round(statistics.mean(r['prompt_tokens'] for r in res), 1),
                'cached_tokens_per_agent': [r['cached_tokens'] for r in res],
                'cache_hits': hits,
                'cache_evictions': evictions,
                'hit_rate_pct': round(100.0 * hits / 6.0, 1),
                'agents': res,
            }
            turns_3b_summary.append(t_row)
            print(
                f"  3b Turn {turn_idx + 1} (6 agents / 4 slots): wall={round_wall}s | "
                f"TTFTs={t_row['ttft_sorted_s']} | cached={t_row['cached_tokens_per_agent']} | "
                f"hits={hits}/6, evictions={evictions}/6",
                flush=True,
            )

    return {
        'exp3a_4x3_shared_4k': {'turns': turns_3a_summary, 'resources': mon_3a.summary()},
        'exp3b_6x2_unique_6k_oversub': {'turns': turns_3b_summary, 'resources': mon_3b.summary()},
    }


# ---------------------------------------------------------------------------
# Exp 4: Long-Context 4-Way Parallel Stress (4 x 24K = ~96K active tokens)
# ---------------------------------------------------------------------------

def build_24k_bundle(agent_id: int, bug_code: str, audit_token: str, target_tokens: int = 24000) -> str:
    """Build a ~24K-token synthetic codebase + logs bundle with 2 buried facts."""
    salt = secrets.token_hex(4)
    header = (
        f"# Production Incident Bundle — Service Node {agent_id} (case={salt})\n"
        f"Inspect the configuration snippets and service logs below. Find:\n"
        f"1. The exact config bug identifier (format BUG_CFG_...) and what parameter is misconfigured.\n"
        f"2. The exact audit verification token (format AUDIT_TOKEN_...).\n\n"
    )
    # ~63 Qwen tokens per log line (digits tokenize individually) -> ~24,000 tokens
    n_blocks = max(100, (target_tokens - 260) // 63)
    bug_pos = int(n_blocks * 0.15)
    tok_pos = int(n_blocks * 0.78)
    parts = [header]
    for i in range(n_blocks):
        if i == bug_pos:
            parts.append(
                f"\n--- FILE: services/worker_{agent_id}.yaml ---\n"
                f"worker_pool:\n"
                f"  node_id: node-{agent_id}\n"
                f"  retry_backoff_ms: -50  # CRITICAL CONFIG BUG: {bug_code} (negative backoff causes tight spin loop)\n"
                f"  max_connections: 128\n"
                f"--- END FILE ---\n\n"
            )
        elif i == tok_pos:
            parts.append(
                f"\n2026-12-04T16:{agent_id:02d}:44Z INFO audit.verify node=node-{agent_id} "
                f"checkpoint=deep_archive verification_token={audit_token} integrity=verified\n\n"
            )
        else:
            parts.append(
                f"2026-12-04T15:{(i // 60) % 60:02d}:{i % 60:02d}Z DEBUG worker_{agent_id} "
                f"req_id={salt}_{i:05d} handler=batch_step_{i % 12} "
                f"slot={agent_id} latency_ms={18 + (i * 7 + agent_id) % 95} "
                f"queue={i % 5} status=200 ok=true\n"
            )
    parts.append(
        '\nReturn ONLY a raw JSON object: {"bug_code": "...", "audit_token": "...", "summary": "..."}'
    )
    return ''.join(parts)


def run_exp4(api_key: str) -> dict[str, Any]:
    print('\n=== EXP 4: Long-Context 4-Way Parallel Stress (4 x ~24K = ~96K Active Tokens) ===', flush=True)
    specs = []
    for i in range(4):
        bug_code = f'BUG_CFG_{i}_{secrets.token_hex(4).upper()}'
        audit_tok = f'AUDIT_TOKEN_{i}_{secrets.token_hex(4).upper()}'
        bundle = build_24k_bundle(i, bug_code, audit_tok, target_tokens=24000)
        specs.append((i, bug_code, audit_tok, bundle))

    bar = threading.Barrier(4)
    with ResourceMonitor(0.25) as mon:
        def run_slot(idx: int, bug_code: str, audit_tok: str, bundle: str) -> dict[str, Any]:
            r = sse_chat_router(
                api_key,
                [{'role': 'user', 'content': bundle}],
                max_tokens=256,
                seed=500 + idx,
                extra=effort_extra('low', cache_prompt=False),
                timeout=300,
                barrier=bar,
            )
            txt = r['content']
            bug_ok = bug_code in txt
            tok_ok = audit_tok in txt
            return {
                'slot': idx,
                'prompt_tokens': r['prompt_tokens'],
                'cached_tokens': r['cached_tokens'],
                'completion_tokens': r['completion_tokens'],
                'ttft_s': r['ttft_s'],
                'wall_s': r['wall_s'],
                'wall_prefill_tps': r['wall_prefill_tps'],
                'engine_prefill_tps': r.get('engine_prefill_tps'),
                'wall_decode_tps': r['wall_decode_tps'],
                'bug_ok': bug_ok,
                'token_ok': tok_ok,
                'both_ok': bug_ok and tok_ok,
                'content_preview': txt.strip()[:180],
                't_start': r['t_start'],
                't_end': r['t_end'],
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(run_slot, i, b, t, txt) for i, b, t, txt in specs]
            slots_res = [f.result() for f in futs]

    wall_all_s = round(max(r['t_end'] for r in slots_res) - min(r['t_start'] for r in slots_res), 3)
    total_prompt_tokens = sum(r['prompt_tokens'] for r in slots_res)
    agg_prefill_tps = round(total_prompt_tokens / max(wall_all_s, 1e-6), 1)
    both_ok_count = sum(1 for r in slots_res if r['both_ok'])
    clean_slots = [{k: v for k, v in r.items() if k not in ('t_start', 't_end')} for r in slots_res]
    out = {
        'wall_all_s': wall_all_s,
        'total_active_prompt_tokens': total_prompt_tokens,
        'agg_wall_prefill_tps': agg_prefill_tps,
        'dual_fact_exact_count': both_ok_count,
        'total_agents': 4,
        'all_passed': both_ok_count == 4,
        'resources': mon.summary(),
        'slots': clean_slots,
    }
    print(
        f"  4x24K stress: total_prompt={total_prompt_tokens} toks | wall={wall_all_s}s | "
        f"agg_prefill={agg_prefill_tps} tok/s | dual_fact={both_ok_count}/4 | "
        f"minVRAM={out['resources']['min_vram_free_mib']} MiB | "
        f"minRAM={out['resources']['min_ram_avail_gib']} GiB",
        flush=True,
    )
    return out


# ---------------------------------------------------------------------------
# Exp 5: Live `omp` Parallel Tool-Using Subagent Swarms (4x and 6x)
# ---------------------------------------------------------------------------

def setup_omp_sandbox(sandbox: Path) -> list[dict[str, Any]]:
    """Create a realistic 6-module Python mini-project in /tmp/qwen4-exp-sandbox."""
    if sandbox.exists():
        shutil.rmtree(sandbox)
    sandbox.mkdir(parents=True, mode=0o700)

    specs: list[dict[str, Any]] = []
    modules = [
        (
            'auth.py',
            'AUTH_SIGNING_KID',
            'max_clock_skew_s',
            lambda code: textwrap.dedent(f'''\
                """Authentication and JWT verification helpers."""
                AUTH_SIGNING_KID = "{code}"
                DEFAULT_TOKEN_TTL_S = 900
                MAX_CLOCK_SKEW_S = 45

                def verify_token_header(header: str) -> dict:
                    if not header.startswith("Bearer "):
                        raise ValueError("missing bearer prefix")
                    # BUG: accepts alg=none when strict flag omitted
                    return {{"kid": AUTH_SIGNING_KID, "skew": MAX_CLOCK_SKEW_S}}
            '''),
            'Use grep or read on auth.py to find the exact string value of AUTH_SIGNING_KID and the integer value of MAX_CLOCK_SKEW_S. Reply with only: KID=<value> SKEW=<int>',
            lambda code: [code, '45'],
        ),
        (
            'billing.py',
            'BILLING_LEDGER_TAG',
            'grace_days',
            lambda code: textwrap.dedent(f'''\
                """Subscription invoice and grace period calculations."""
                BILLING_LEDGER_TAG = "{code}"
                INVOICE_GRACE_DAYS = 14
                TAX_BASIS_POINTS = 825

                def compute_total_cents(subtotal: int) -> int:
                    # BUG: truncates fractional cents instead of half-up rounding
                    return subtotal + (subtotal * TAX_BASIS_POINTS) // 10000
            '''),
            'Use grep or read on billing.py to find the exact string value of BILLING_LEDGER_TAG and the integer value of TAX_BASIS_POINTS. Reply with only: TAG=<value> BPS=<int>',
            lambda code: [code, '825'],
        ),
        (
            'cache.py',
            'CACHE_EPOCH_ID',
            'eviction_watermark',
            lambda code: textwrap.dedent(f'''\
                """Local LRU + TTL cache coordinator."""
                CACHE_EPOCH_ID = "{code}"
                MAX_ENTRIES = 4096
                EVICTION_WATERMARK_PCT = 88

                def should_evict(count: int) -> bool:
                    # BUG: off-by-one uses > instead of >=
                    return (count * 100) > (MAX_ENTRIES * EVICTION_WATERMARK_PCT)
            '''),
            'Use grep or read on cache.py to find the exact string value of CACHE_EPOCH_ID and the integer value of EVICTION_WATERMARK_PCT. Reply with only: EPOCH=<value> PCT=<int>',
            lambda code: [code, '88'],
        ),
        (
            'dispatcher.py',
            'DISPATCH_QUEUE_KEY',
            'retry_cap',
            lambda code: textwrap.dedent(f'''\
                """Async job dispatcher and dead-letter queue routing."""
                DISPATCH_QUEUE_KEY = "{code}"
                MAX_RETRY_ATTEMPTS = 7
                BACKOFF_BASE_MS = 250

                def next_delay_ms(attempt: int) -> int:
                    # BUG: unbounded exponential growth without max cap
                    return BACKOFF_BASE_MS * (2 ** attempt)
            '''),
            'Use grep or read on dispatcher.py to find the exact string value of DISPATCH_QUEUE_KEY and the integer value of MAX_RETRY_ATTEMPTS. Reply with only: KEY=<value> RETRIES=<int>',
            lambda code: [code, '7'],
        ),
        (
            'metrics.py',
            'METRICS_NAMESPACE',
            'flush_interval',
            lambda code: textwrap.dedent(f'''\
                """Prometheus and monotonic histogram exporter."""
                METRICS_NAMESPACE = "{code}"
                FLUSH_INTERVAL_MS = 1250
                HISTOGRAM_BUCKETS = 12

                def record_latency(name: str, ms: float) -> tuple[str, float]:
                    return (f"{{METRICS_NAMESPACE}}.{{name}}", round(ms, 3))
            '''),
            'Use grep or read on metrics.py to find the exact string value of METRICS_NAMESPACE and the integer value of FLUSH_INTERVAL_MS. Reply with only: NS=<value> FLUSH=<int>',
            lambda code: [code, '1250'],
        ),
        (
            'storage.py',
            'STORAGE_BUCKET_ID',
            'chunk_kib',
            lambda code: textwrap.dedent(f'''\
                """NVMe shard checkpoint writer and CRC verifier."""
                STORAGE_BUCKET_ID = "{code}"
                CHECKPOINT_CHUNK_KIB = 512
                SYNC_FSYNC_ENABLED = True

                def chunk_path(shard: int) -> str:
                    return f"/var/data/{{STORAGE_BUCKET_ID}}/shard_{{shard:03d}}.bin"
            '''),
            'Use grep or read on storage.py to find the exact string value of STORAGE_BUCKET_ID and the integer value of CHECKPOINT_CHUNK_KIB. Reply with only: BUCKET=<value> CHUNK=<int>',
            lambda code: [code, '512'],
        ),
    ]

    (sandbox / 'config.py').write_text(
        '"""Shared config."""\nAPP_NAME = "strata-mini-service"\nENV = "staging"\n',
        encoding='utf-8',
    )

    for idx, (fname, sym, _label, body_fn, prompt, expect_fn) in enumerate(modules):
        code = f'M{idx}_{secrets.token_hex(5).upper()}'
        (sandbox / fname).write_text(body_fn(code), encoding='utf-8')
        specs.append({
            'agent': idx,
            'file': fname,
            'symbol': sym,
            'expected_tokens': expect_fn(code),
            'prompt': prompt,
        })
    return specs


def run_omp_swarm(sandbox: Path, specs: list[dict[str, Any]], label: str, max_time_s: int = 120) -> dict[str, Any]:
    n = len(specs)
    bar = threading.Barrier(n)
    with ResourceMonitor(0.25) as mon:
        def run_one(spec: dict[str, Any]) -> dict[str, Any]:
            cmd = [
                'omp',
                '--cwd', str(sandbox),
                '--model', f"{os.environ.get('INFER_OMP_PROVIDER', 'infer')}/{MODEL}",
                '--no-session', '--no-context-files', '--no-rules', '--no-title',
                '--no-tools', '--tools', 'read,grep', '--offline',
                '--thinking', 'low', '--mode', 'json',
                '--max-time', str(max_time_s),
                '--system-prompt', 'Use read or grep to inspect the requested file in the workspace, then answer concisely in the exact requested format.',
                '-p', spec['prompt'],
            ]
            bar.wait(timeout=30)
            t0 = time.monotonic()
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=max_time_s + 30)
            wall = round(time.monotonic() - t0, 3)

            final_text = ''
            tool_calls = 0
            tool_names: list[str] = []
            stream_errors = 0
            for line in p.stdout.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                etype = ev.get('type')
                if etype == 'tool_execution_end':
                    tool_calls += 1
                    tname = ev.get('toolName') or ev.get('tool_name') or 'unknown'
                    tool_names.append(str(tname))
                elif etype == 'message_end' and (ev.get('message') or {}).get('role') == 'assistant':
                    blocks = ev['message'].get('content') or []
                    txt = ''.join(b.get('text', '') for b in blocks if b.get('type') == 'text').strip()
                    if txt:
                        final_text = txt
                elif etype == 'message_update' and (ev.get('assistantMessageEvent') or {}).get('type') == 'error':
                    stream_errors += 1

            expected_ok = all(tok in final_text for tok in spec['expected_tokens'])
            ok = (p.returncode == 0 and stream_errors == 0 and tool_calls >= 1 and expected_ok)
            return {
                'agent': spec['agent'],
                'file': spec['file'],
                'rc': p.returncode,
                'wall_s': wall,
                'tool_calls': tool_calls,
                'tool_names': tool_names,
                'stream_errors': stream_errors,
                'expected_ok': expected_ok,
                'ok': ok,
                'answer_preview': final_text[:120],
                'stderr_tail': p.stderr.strip()[-200:] if not ok else '',
            }

        t_all0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
            futs = [ex.submit(run_one, s) for s in specs]
            agents = [f.result() for f in futs]
        wall_all = round(time.monotonic() - t_all0, 3)

    sum_ind = round(sum(a['wall_s'] for a in agents), 3)
    speedup = round(sum_ind / max(wall_all, 1e-6), 2)
    pass_count = sum(1 for a in agents if a['ok'])
    out = {
        'label': label,
        'n_agents': n,
        'wall_all_s': wall_all,
        'sum_individual_s': sum_ind,
        'overlap_speedup': speedup,
        'pass_count': pass_count,
        'all_passed': pass_count == n,
        'resources': mon.summary(),
        'agents': agents,
    }
    print(
        f"  {label} ({n}x live omp): pass={pass_count}/{n} | combined_wall={wall_all}s vs sum={sum_ind}s "
        f"(speedup={speedup}x) | walls={[a['wall_s'] for a in agents]} | "
        f"minVRAM={out['resources']['min_vram_free_mib']} MiB",
        flush=True,
    )
    return out


def run_exp5() -> dict[str, Any]:
    print('\n=== EXP 5: Live `omp` Parallel Tool-Using Subagent Swarms (4x and 6x) ===', flush=True)
    specs = setup_omp_sandbox(SANDBOX_DIR)
    res_4x = run_omp_swarm(SANDBOX_DIR, specs[:4], 'exp5a_4x_omp', max_time_s=90)
    res_6x = run_omp_swarm(SANDBOX_DIR, specs[:6], 'exp5b_6x_omp', max_time_s=120)
    return {'exp5a_4x_omp': res_4x, 'exp5b_6x_omp': res_6x}


# ---------------------------------------------------------------------------
# Exp 6: Prompting Style A/B (Structured Concise vs Verbose Unstructured)
# ---------------------------------------------------------------------------

EXP6_CASES = [
    {
        'id': 'ticket_0',
        'input': 'Alert #9042: Payment webhook service in eu-west-1 returned HTTP 502 for 14 minutes starting 09:12 UTC after deploying build v4.18.2; rollback to v4.18.1 restored service. Assign to team payments-sre with severity high.',
        'expected': {'service': 'payment', 'region': 'eu-west-1', 'severity': 'high', 'action': 'rollback'},
    },
    {
        'id': 'ticket_1',
        'input': 'Incident #9043: Redis session cache in us-east-2 hit 99% memory saturation at 14:40 UTC causing login timeouts; scaling cluster from 3 to 6 shards resolved it. Owner is platform-infra, severity critical.',
        'expected': {'service': 'redis', 'region': 'us-east-2', 'severity': 'critical', 'action': 'scale'},
    },
    {
        'id': 'ticket_2',
        'input': 'Notice #9044: Nightly ETL worker in ap-south-1 experienced 22s query spikes due to a missing composite index on orders(created_at, tenant_id); adding the index fixed latency. Assign data-eng, severity medium.',
        'expected': {'service': 'etl', 'region': 'ap-south-1', 'severity': 'medium', 'action': 'index'},
    },
    {
        'id': 'ticket_3',
        'input': 'Ticket #9045: Static asset CDN edge in us-west-2 served stale CSS bundles for 8 minutes because cache-control headers lacked must-revalidate; purging the edge cache resolved it. Owner web-edge, severity low.',
        'expected': {'service': 'cdn', 'region': 'us-west-2', 'severity': 'low', 'action': 'purge'},
    },
]

STYLE_A_SYSTEM = textwrap.dedent("""\
Extract incident triage fields into a single raw JSON object.
Schema:
{"ticket_id": int, "service": str, "region": str, "severity": "critical"|"high"|"medium"|"low", "owner": str, "action": str}
Example:
Input: "Alert #100: Search API in us-east-1 failed; restart fixed it. Owner search-ops, severity high."
Output: {"ticket_id": 100, "service": "search-api", "region": "us-east-1", "severity": "high", "owner": "search-ops", "action": "restart"}
Rules: Output ONLY raw JSON. No markdown fences, no commentary.
""")

STYLE_B_SYSTEM = textwrap.dedent("""\
You are a helpful site reliability engineering assistant who reads operational alerts, incident tickets,
post-incident summaries, and infrastructure notices from our distributed cloud platform and helps triage them
for downstream automation tools and dashboards. When a user sends you an incident report or ticket notice,
please read through the description carefully, identify the numeric ticket or alert identifier, figure out
which backend service or component was impacted, determine the cloud region where the issue occurred,
assess the stated severity level (such as critical, high, medium, or low), note which engineering team or
owner is responsible for following up on the incident, and briefly summarize the remediation action that
resolved the incident (for example rollback, scale, index, purge, or restart). Please try to format your
response as a JSON object containing the keys ticket_id, service, region, severity, owner, and action so
our scripts can parse it easily. Be thorough and accurate with every detail from the ticket text, and make
sure you don't miss any fields mentioned in the report. If helpful you can think carefully about the wording
in the ticket before producing your JSON response.
""")


def grade_exp6_item(content: str, expected: dict[str, str]) -> dict[str, Any]:
    obj, strict_raw, fenced_ok = extract_json_object(content)
    required_keys = ('ticket_id', 'service', 'region', 'severity', 'owner', 'action')
    if not obj:
        return {
            'strict_raw_json': False,
            'fenced_or_raw_json': False,
            'schema_and_values_ok': False,
        }
    keys_ok = all(k in obj and obj[k] not in (None, '') for k in required_keys)
    tid_ok = isinstance(obj.get('ticket_id'), int)
    reg_ok = expected['region'] in str(obj.get('region', '')).lower()
    sev_ok = expected['severity'] == str(obj.get('severity', '')).strip().lower()
    svc_ok = expected['service'] in str(obj.get('service', '')).lower()
    act_ok = expected['action'] in str(obj.get('action', '')).lower()
    return {
        'strict_raw_json': strict_raw,
        'fenced_or_raw_json': fenced_ok,
        'schema_and_values_ok': bool(keys_ok and tid_ok and reg_ok and sev_ok and svc_ok and act_ok),
    }


def run_exp6(api_key: str) -> dict[str, Any]:
    print('\n=== EXP 6: Prompting Style A/B (Structured Concise vs Verbose Unstructured) x (off, low) under 4x Load ===', flush=True)
    conditions = [
        ('A_structured_concise', STYLE_A_SYSTEM, 'off'),
        ('B_verbose_unstructured', STYLE_B_SYSTEM, 'off'),
        ('A_structured_concise', STYLE_A_SYSTEM, 'low'),
        ('B_verbose_unstructured', STYLE_B_SYSTEM, 'low'),
    ]
    rows: list[dict[str, Any]] = []
    for style_name, sys_prompt, tier in conditions:
        bar = threading.Barrier(4)
        with ResourceMonitor(0.25) as mon:
            def run_case(idx: int, case: dict[str, Any]) -> dict[str, Any]:
                r = sse_chat_router(
                    api_key,
                    [
                        {'role': 'system', 'content': sys_prompt},
                        {'role': 'user', 'content': case['input']},
                    ],
                    max_tokens=512,
                    seed=600 + idx,
                    extra=effort_extra(tier, cache_prompt=False),
                    timeout=180,
                    barrier=bar,
                )
                g = grade_exp6_item(r['content'], case['expected'])
                return {
                    'case_id': case['id'],
                    'prompt_tokens': r['prompt_tokens'],
                    'completion_tokens': r['completion_tokens'],
                    'reasoning_chars': r['reasoning_chars'],
                    'ttft_s': r['ttft_s'],
                    'wall_s': r['wall_s'],
                    't_start': r['t_start'],
                    't_end': r['t_end'],
                    **g,
                }

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                futs = [ex.submit(run_case, i, c) for i, c in enumerate(EXP6_CASES)]
                res = [f.result() for f in futs]

        wall_all_s = round(max(r['t_end'] for r in res) - min(r['t_start'] for r in res), 3)
        strict_ok = sum(1 for r in res if r['strict_raw_json'])
        fenced_ok = sum(1 for r in res if r['fenced_or_raw_json'])
        schema_ok = sum(1 for r in res if r['schema_and_values_ok'])
        mean_prompt = round(statistics.mean(r['prompt_tokens'] for r in res), 1)
        mean_comp = round(statistics.mean(r['completion_tokens'] for r in res), 1)
        sum_total_toks = sum(r['prompt_tokens'] + r['completion_tokens'] for r in res)
        toks_per_valid = round(sum_total_toks / schema_ok, 1) if schema_ok else None

        clean_cases = [{k: v for k, v in r.items() if k not in ('t_start', 't_end')} for r in res]
        row = {
            'style': style_name,
            'tier': tier,
            'strict_raw_json_count': strict_ok,
            'fenced_or_raw_json_count': fenced_ok,
            'schema_and_values_ok_count': schema_ok,
            'total_cases': 4,
            'wall_all_s': wall_all_s,
            'ttft_median_s': round(statistics.median(r['ttft_s'] for r in res), 3),
            'wall_median_s': round(statistics.median(r['wall_s'] for r in res), 3),
            'prompt_tokens_mean': mean_prompt,
            'completion_tokens_mean': mean_comp,
            'total_tokens_per_valid': toks_per_valid,
            'resources': mon.summary(),
            'cases': clean_cases,
        }
        rows.append(row)
        print(
            f"  {style_name:22s} tier={tier:3s}: strictJSON={strict_ok}/4 | anyJSON={fenced_ok}/4 | "
            f"schemaOK={schema_ok}/4 | wall={wall_all_s}s | prompt={mean_prompt} | comp={mean_comp}",
            flush=True,
        )
    return {'conditions': rows}


# ---------------------------------------------------------------------------
# Local self-test (no GPU switch)
# ---------------------------------------------------------------------------

def run_selftest() -> None:
    print('Running local selftest (no GPU switch)...')
    key = load_router_api_key()
    assert len(key) > 0
    print('  [OK] models.yml router API key loaded (value withheld)')

    # Test Task A grader with reference solution
    ref_a = textwrap.dedent("""\
    import threading, time
    class TokenBucketLimiter:
        def __init__(self, capacity: float, refill_rate: float, clock=time.monotonic):
            if capacity <= 0 or refill_rate < 0:
                raise ValueError("invalid params")
            self.capacity = float(capacity)
            self.refill_rate = float(refill_rate)
            self.clock = clock
            self.tokens = float(capacity)
            self.last_ts = self.clock()
            self._lock = threading.Lock()
        def _refill(self):
            now = self.clock()
            if now > self.last_ts:
                self.tokens = min(self.capacity, self.tokens + (now - self.last_ts) * self.refill_rate)
                self.last_ts = now
        def try_acquire(self, cost: float = 1.0) -> bool:
            if cost <= 0:
                raise ValueError("cost must be > 0")
            if cost > self.capacity:
                return False
            with self._lock:
                self._refill()
                if self.tokens >= cost:
                    self.tokens -= cost
                    return True
                return False
        def available(self) -> float:
            with self._lock:
                self._refill()
                return self.tokens
    """)
    ok_a, msg_a = run_python_grader(ref_a, TASK_A_TESTS)
    assert ok_a, f'Task A reference failed: {msg_a}'
    print(f'  [OK] Task A grader verified: {msg_a}')

    # Test Task B grader with reference solution
    ref_b = textwrap.dedent("""\
    from collections import OrderedDict
    import time
    class TTLCache:
        def __init__(self, capacity: int, clock=time.monotonic):
            if capacity < 0:
                raise ValueError("capacity must be >= 0")
            self.capacity = capacity
            self.clock = clock
            self._data = OrderedDict()
        def put(self, key, value, ttl: float) -> None:
            if self.capacity == 0:
                return
            if ttl <= 0:
                self._data.pop(key, None)
                return
            now = self.clock()
            exp = now + ttl
            if key in self._data:
                self._data.move_to_end(key)
                self._data[key] = (value, exp)
                return
            if len(self._data) >= self.capacity:
                self.purge()
                while len(self._data) >= self.capacity:
                    self._data.popitem(last=False)
            self._data[key] = (value, exp)
        def get(self, key, default=None):
            item = self._data.get(key)
            if item is None:
                return default
            val, exp = item
            if self.clock() >= exp:
                del self._data[key]
                return default
            self._data.move_to_end(key)
            return val
        def delete(self, key) -> bool:
            item = self._data.pop(key, None)
            if item is None:
                return False
            return self.clock() < item[1]
        def purge(self) -> int:
            now = self.clock()
            expired = [k for k, (_, exp) in self._data.items() if now >= exp]
            for k in expired:
                del self._data[k]
            return len(expired)
        def __len__(self) -> int:
            now = self.clock()
            return sum(1 for _, (_, exp) in self._data.items() if now < exp)
    """)
    ok_b, msg_b = run_python_grader(ref_b, TASK_B_TESTS)
    assert ok_b, f'Task B reference failed: {msg_b}'
    print(f'  [OK] Task B grader verified: {msg_b}')

    # Test Task C grader
    ref_c = json.dumps({
        'vulnerabilities': [
            {'id': 'sql_injection', 'line': 17, 'severity': 'critical', 'fix': 'Use parameterized SQL query with ? placeholder'},
            {'id': 'path_traversal', 'line': 24, 'severity': 'high', 'fix': 'Resolve os.path.realpath and verify commonpath against EXPORT_DIR'},
            {'id': 'timing_attack', 'line': 31, 'severity': 'medium', 'fix': 'Use hmac.compare_digest for constant-time token comparison'},
        ]
    })
    ok_c, info_c = grade_task_c(ref_c)
    assert ok_c, f'Task C ref failed: {info_c}'
    print(f'  [OK] Task C grader verified: {info_c}')

    # Test Task D grader
    ok_d, info_d = grade_task_d('{"order": "FADBCE", "x": 27, "y": 19}')
    assert ok_d, f'Task D ref failed: {info_d}'
    print(f'  [OK] Task D grader verified: {info_d}')

    # Test Exp 6 grader
    g6 = grade_exp6_item(
        '{"ticket_id": 9042, "service": "payment-webhook", "region": "eu-west-1", "severity": "high", "owner": "payments-sre", "action": "rollback"}',
        EXP6_CASES[0]['expected'],
    )
    assert g6['strict_raw_json'] and g6['schema_and_values_ok']
    print(f'  [OK] Exp 6 grader verified: {g6}')

    # Test sandbox setup & cleanup
    specs = setup_omp_sandbox(SANDBOX_DIR)
    assert len(specs) == 6 and (SANDBOX_DIR / 'auth.py').exists()
    shutil.rmtree(SANDBOX_DIR)
    print('  [OK] Sandbox setup & cleanup verified')
    print('SELFTEST PASSED!')


# ---------------------------------------------------------------------------
# Main campaign runner
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selftest', action='store_true', help='Verify graders and key loader locally without switching GPU')
    args = parser.parse_args()
    if args.selftest:
        run_selftest()
        return

    os.umask(0o077)
    api_key = load_router_api_key()
    run_dir = HERE / f'prompt-exp-4x128k-{time.time_ns()}'
    run_dir.mkdir(mode=0o700)

    out: dict[str, Any] = {
        'model': MODEL,
        'fallback_model': FALLBACK,
        'arm': 'mtp1-sp4-mq4all-bmtp1-kvk8v4-kvr16384-vr2200-pw13-pleram',
        'router_endpoint': f'http://{ROUTER_HOST}:{ROUTER_PORT}/v1/chat/completions',
        'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'run_dir': str(run_dir),
        'status': 'running',
    }

    require_shared_data_root()

    with CAMPAIGN_LOCK.open('rb') as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            print(f'Switching live GPU to {MODEL} ...', flush=True)
            out['switch_to_4x_s'] = switch_local(MODEL, run_dir)
            print(f'Switched to {MODEL} in {out["switch_to_4x_s"]}s', flush=True)

            slots = get_slots(api_key)
            vfree, vused = read_gpu_mem()
            hmem = read_host_mem()
            out['preflight'] = {
                'slot_count': len(slots),
                'slots': slots,
                'idle_vram_free_mib': vfree,
                'idle_vram_used_mib': vused,
                **hmem,
            }
            print('PREFLIGHT:', json.dumps({k: v for k, v in out['preflight'].items() if k != 'slots'}), flush=True)
            if len(slots) != 4 or any(s.get('n_ctx') != 131072 for s in slots):
                raise RuntimeError(f'Unexpected slots layout: {slots}')

            # Short warmup through :8090
            w = sse_chat_router(
                api_key,
                [{'role': 'user', 'content': 'Reply with OK only.'}],
                max_tokens=16,
                extra=effort_extra('off', cache_prompt=False),
                timeout=60,
            )
            out['warmup'] = {'ttft_s': w['ttft_s'], 'wall_s': w['wall_s'], 'content': w['content'].strip()[:32]}
            print('WARMUP:', json.dumps(out['warmup']), flush=True)

            with ResourceMonitor(0.4) as global_mon:
                out['exp1_parallel_scaling'] = run_exp1(api_key)
                out['exp2_swe_quality_efforts'] = run_exp2(api_key)
                out['exp3_prefix_caching'] = run_exp3(api_key)
                out['exp4_long_context_4x24k'] = run_exp4(api_key)
                out['exp5_live_omp_swarms'] = run_exp5()
                out['exp6_prompt_style_ab'] = run_exp6(api_key)

            out['global_resources'] = global_mon.summary()
            out['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
            out['status'] = 'completed'
            print('\nGLOBAL_RESOURCES:', json.dumps(out['global_resources']), flush=True)
        except BaseException as exc:
            out['status'] = 'error'
            out['error'] = repr(exc)
            raise
        finally:
            if SANDBOX_DIR.exists():
                shutil.rmtree(SANDBOX_DIR, ignore_errors=True)
                print(f'Cleaned up {SANDBOX_DIR}', flush=True)

            print(f'Restoring fallback {FALLBACK} ...', flush=True)
            out['restore_s'] = switch_local(FALLBACK, run_dir)
            active = subprocess.check_output(
                ['systemctl', '--user', 'is-active', 'picker-local.service'], text=True
            ).strip()
            idle_p = subprocess.run(
                [sys.executable, '-B', str(APP / 'scripts/picker-local.py'), 'idle', FALLBACK],
                capture_output=True, text=True, timeout=20,
            )
            vfree_end, vused_end = read_gpu_mem()
            hmem_end = read_host_mem()
            out['restore_check'] = {
                'model': FALLBACK,
                'service_active': active,
                'idle_rc': idle_p.returncode,
                'vram_free_mib': vfree_end,
                'vram_used_mib': vused_end,
                **hmem_end,
                'passed': (active == 'active' and idle_p.returncode == 0 and vfree_end >= 2500),
            }
            print('RESTORE_CHECK:', json.dumps(out['restore_check']), flush=True)

            RECEIPT.parent.mkdir(parents=True, exist_ok=True)
            RECEIPT.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
            print(f'Wrote receipt: {RECEIPT}', flush=True)

    if out['status'] != 'completed' or not out['restore_check']['passed']:
        sys.exit(1)


if __name__ == '__main__':
    main()
