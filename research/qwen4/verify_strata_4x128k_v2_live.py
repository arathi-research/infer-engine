#!/usr/bin/env python3
"""End-to-end live verification of sealed picker-qwen4-strata-4x128k-v2 on infer."""
import concurrent.futures
import fcntl
import http.client
import json
import os
import secrets
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import closing
from pathlib import Path
from gpu_data_root import require_shared_data_root

BASE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'inference-skill-20261117')
APP = Path.home() / 'app/infer-server'
HERE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/optimization')
CAMPAIGN_LOCK = BASE / '.next128-gpu-campaign.lock'
SWITCH_LOCK = APP / '.engine-state.switch.lock'
KEY = json.loads((Path.home() / '.config/strata/sglang-quality.json').read_text())['api_key']
RECEIPT = HERE / 'workers/strata-4x128k-v2-live-verify.json'
MODEL = 'qwen4-strata-4x128k'
FALLBACK = 'qwen4-35b-a3b'
RELEASE_ID = 'picker-qwen4-strata-4x128k-v2'
RELEASE_JSON = BASE / RELEASE_ID / 'release.json'


def gpu_free_mib() -> int:
    return int(subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        text=True,
    ).strip())


def ram_avail_gib() -> float:
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            kib = int(line.split()[1])
            return round(kib / (1024 * 1024), 2)
    return 0.0


def picker_cgroup_path() -> Path | None:
    cg = subprocess.check_output(
        ['systemctl', '--user', 'show', 'picker-local.service', '-p', 'ControlGroup', '--value'],
        text=True,
    ).strip()
    if not cg:
        return None
    return Path('/sys/fs/cgroup' + cg)


def cgroup_swap_bytes() -> int:
    cg = picker_cgroup_path()
    if cg is None:
        return 0
    try:
        return int((cg / 'memory.swap.current').read_text().strip())
    except OSError:
        return 0


def find_engine_argv() -> list[str]:
    cg = picker_cgroup_path()
    if cg is None:
        return []
    pids = []
    for p in [cg / 'cgroup.procs', *cg.glob('**/cgroup.procs')]:
        try:
            pids.extend(int(x) for x in p.read_text().split())
        except OSError:
            pass
    for pid in pids:
        try:
            raw = (Path(f'/proc/{pid}/cmdline')).read_bytes()
            argv = [a.decode('utf-8', 'replace') for a in raw.split(b'\x00') if a]
            if argv and Path(argv[0]).name == 'strata':
                return argv
        except OSError:
            pass
    return []


def has_flag_pair(argv: list[str], flag: str, val: str) -> bool:
    for i in range(len(argv) - 1):
        if argv[i] == flag and argv[i + 1] == val:
            return True
    return False


class ResourceSampler:
    def __init__(self):
        self.stop = threading.Event()
        self.min_vram_mib = 999999
        self.min_ram_gib = 999999.0
        self.swap_max = 0
        self.samples = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.stop.is_set():
            try:
                self.min_vram_mib = min(self.min_vram_mib, gpu_free_mib())
                self.min_ram_gib = min(self.min_ram_gib, ram_avail_gib())
                self.swap_max = max(self.swap_max, cgroup_swap_bytes())
                self.samples += 1
            except Exception:
                pass
            self.stop.wait(0.4)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join(timeout=3)


def switch_local(model: str, log_dir: Path) -> float:
    for attempt in range(3):
        stamp = str(time.monotonic_ns())
        env = dict(os.environ, PICKER_SELECTION_NS=stamp)
        env.pop('QWEN4_TRIAL_ARM', None)
        env.pop('QWEN4_STRATA_ARM', None)
        logf = log_dir / f'switch-{model}-{stamp}.log'
        t0 = time.monotonic()
        with logf.open('xb') as log:
            p = subprocess.run([
                'flock', '-xn', '--close', str(SWITCH_LOCK),
                str(APP / 'scripts/switch-engine.sh'), '--switch-lease', 'local', model,
            ], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=480)
        dt = round(time.monotonic() - t0, 2)
        if p.returncode == 0:
            return dt
        txt = logf.read_text(errors='replace')
        if attempt < 2 and '"phase": "picker-monitor"' in txt and '"status": "incomplete_observation"' in txt:
            time.sleep(1.5)
            continue
        raise RuntimeError(f'switch to {model} failed rc={p.returncode}:\n{txt[-1200:]}')
    raise RuntimeError(f'switch to {model} exhausted retries')


def get_slots():
    with closing(http.client.HTTPConnection('127.0.0.1', 8080, timeout=10)) as conn:
        conn.request('GET', '/slots', headers={'Authorization': 'Bearer ' + KEY})
        resp = conn.getresponse()
        body = resp.read()
        if resp.status != 200:
            raise RuntimeError(f'/slots HTTP {resp.status}: {body[:200]!r}')
        return json.loads(body)


def stream_chat(messages: list[dict], *, max_tokens: int = 48, extra: dict | None = None, timeout: int = 180) -> dict:
    payload = {
        'model': MODEL,
        'messages': messages,
        'temperature': 0,
        'max_tokens': max_tokens,
        'stream': True,
        'stream_options': {'include_usage': True},
        'chat_template_kwargs': {'enable_thinking': False},
    }
    if extra:
        payload.update(extra)
    t0 = time.monotonic()
    first_tok_t = None
    content_parts = []
    usage = {}
    finish_reason = None
    with closing(http.client.HTTPConnection('127.0.0.1', 8090, timeout=timeout)) as conn:
        conn.request('POST', '/v1/chat/completions', body=json.dumps(payload).encode(), headers={
            'Authorization': 'Bearer ' + KEY,
            'Content-Type': 'application/json',
            'Connection': 'close',
        })
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode('utf-8', 'replace')
            raise RuntimeError(f'HTTP {resp.status}: {err_body[:300]}')
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode('utf-8', 'replace').strip()
            if not line.startswith('data:'):
                continue
            data = line[5:].strip()
            if data == '[DONE]':
                break
            chunk = json.loads(data)
            if chunk.get('usage'):
                usage = chunk['usage']
            choices = chunk.get('choices') or []
            if choices:
                delta = choices[0].get('delta') or {}
                txt = delta.get('content') or delta.get('reasoning_content') or ''
                if txt and first_tok_t is None:
                    first_tok_t = time.monotonic()
                if delta.get('content'):
                    content_parts.append(delta['content'])
                if choices[0].get('finish_reason'):
                    finish_reason = choices[0]['finish_reason']
    wall = round(time.monotonic() - t0, 4)
    ttft = round((first_tok_t - t0) if first_tok_t is not None else wall, 4)
    pt = int(usage.get('prompt_tokens') or 0)
    ct = int(usage.get('completion_tokens') or 0)
    cached = int(((usage.get('prompt_tokens_details') or {}).get('cached_tokens')) or 0)
    return {
        'prompt_tokens': pt,
        'cached_tokens': cached,
        'cache_hit_pct': round((100.0 * cached / pt), 2) if pt else 0.0,
        'completion_tokens': ct,
        'ttft_s': ttft,
        'wall_s': wall,
        'finish_reason': finish_reason,
        'content': ''.join(content_parts).strip(),
    }


def make_synthetic_doc(tag: str, n_blocks: int) -> str:
    lines = [f'# Service Spec {tag}']
    for i in range(n_blocks):
        lines.append(
            f'Module {tag}-M{i:03d}: worker_pool={4 + (i % 7)}, queue_depth={128 + i * 3}, '
            f'retry_backoff_ms={50 + (i % 19) * 10}, checksum=H{tag}_{i:04d}_{(i * 37) % 997:03d}, '
            f'owner=team_{(i % 11):02d}, shard_route=/v2/{tag}/partition/{i:03d}/state.'
        )
    return '\n'.join(lines)


def run_check_a_r1() -> dict:
    """Live Check A (R1): 6 unique ~6.3K agents x 2 turns through :8090 -> 6/6 Turn 2 hits, 0 evictions."""
    agents_msgs = []
    for i in range(6):
        token = f'R1A{i}_{secrets.token_hex(4).upper()}'
        doc = make_synthetic_doc(f'AG{i}_{token}', 135)  # ~6.2K-6.5K tokens
        msgs = [
            {'role': 'system', 'content': f'You are agent {i} ({token}). Answer concisely from the spec.'},
            {'role': 'user', 'content': f'{doc}\n\nAcknowledge agent token {token} and state Module 000 worker_pool.'},
        ]
        agents_msgs.append((i, token, msgs))

    def run_turn(turn_idx: int):
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(stream_chat, msgs, max_tokens=48) for _, _, msgs in agents_msgs]
            res = [f.result() for f in futs]
        wall = round(time.monotonic() - t0, 3)
        return wall, res

    t1_wall, t1_res = run_turn(1)
    for (i, token, msgs), r in zip(agents_msgs, t1_res):
        msgs.append({'role': 'assistant', 'content': r['content'] or f'Acknowledged {token}.'})
        msgs.append({'role': 'user', 'content': f'Confirm agent {i} token {token} and Module 001 queue_depth in one short line.'})

    t2_wall, t2_res = run_turn(2)
    hits = sum(1 for r in t2_res if r['cached_tokens'] >= 5000 and r['cache_hit_pct'] >= 90.0)
    evictions = 6 - hits
    t2_ttfts = [r['ttft_s'] for r in t2_res]
    return {
        'turn1': {
            'round_wall_s': t1_wall,
            'prompt_tokens': [r['prompt_tokens'] for r in t1_res],
            'ttft_median_s': round(statistics.median(r['ttft_s'] for r in t1_res), 4),
            'ttft_max_s': max(r['ttft_s'] for r in t1_res),
        },
        'turn2': {
            'round_wall_s': t2_wall,
            'prompt_tokens': [r['prompt_tokens'] for r in t2_res],
            'cached_tokens': [r['cached_tokens'] for r in t2_res],
            'cache_hit_pcts': [r['cache_hit_pct'] for r in t2_res],
            'ttfts_s': t2_ttfts,
            'ttft_median_s': round(statistics.median(t2_ttfts), 4),
            'ttft_max_s': max(t2_ttfts),
            'cache_hits': hits,
            'evictions': evictions,
        },
        'passed': (hits == 6 and evictions == 0),
    }


def run_check_b_r2_auto() -> dict:
    """Live Check B (R2 auto-injection): 1 warm + 4 cold siblings sharing a ~4.1K system prompt WITHOUT strata_prefix."""
    shared_sys = (
        'You are a deterministic engineering assistant. Follow the shared architecture manual below.\n'
        + make_synthetic_doc('SHARED_R2_AUTO', 88)  # ~4,090 tokens
    )
    assert len(shared_sys) >= 1024
    # 1 warm agent first (NO strata_prefix in payload!)
    warm_msgs = [
        {'role': 'system', 'content': shared_sys},
        {'role': 'user', 'content': 'Warm check: report Module SHARED_R2_AUTO-M000 worker_pool in 5 words.'},
    ]
    warm = stream_chat(warm_msgs, max_tokens=48)

    # 4 cold siblings concurrently (NO strata_prefix in payload!)
    sib_prompts = [
        'Sibling 0: report Module SHARED_R2_AUTO-M010 queue_depth in 5 words.',
        'Sibling 1: report Module SHARED_R2_AUTO-M020 retry_backoff_ms in 5 words.',
        'Sibling 2: report Module SHARED_R2_AUTO-M030 owner in 5 words.',
        'Sibling 3: report Module SHARED_R2_AUTO-M040 shard_route in 5 words.',
    ]
    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(stream_chat, [{'role': 'system', 'content': shared_sys}, {'role': 'user', 'content': q}], max_tokens=48)
            for q in sib_prompts
        ]
        sibs = [f.result() for f in futs]
    wall = round(time.monotonic() - t0, 4)
    cached_list = [s['cached_tokens'] for s in sibs]
    ttfts = [s['ttft_s'] for s in sibs]
    med_ttft = round(statistics.median(ttfts), 4)
    hits = sum(1 for c in cached_list if c >= 3500)
    return {
        'system_chars': len(shared_sys),
        'client_sent_strata_prefix': False,
        'warm': {
            'prompt_tokens': warm['prompt_tokens'],
            'cached_tokens': warm['cached_tokens'],
            'ttft_s': warm['ttft_s'],
            'wall_s': warm['wall_s'],
        },
        'siblings': {
            'round_wall_s': wall,
            'prompt_tokens': [s['prompt_tokens'] for s in sibs],
            'cached_tokens': cached_list,
            'ttfts_s': ttfts,
            'ttft_median_s': med_ttft,
            'ttft_max_s': max(ttfts),
            'cache_hits': hits,
        },
        'passed': (hits == 4 and med_ttft < 1.0),
    }


def run_check_c_mismatch_and_omp(work_dir: Path) -> dict:
    """Live Check C: differing system-tail safety probe + 4x simultaneous live omp subagents."""
    base_sys = (
        'You are an irc subagent worker. Obey the shared handbook.\n'
        + make_synthetic_doc('MISMATCH_BASE', 72)
    )
    mismatch_res = []
    for idx in range(2):
        tail = f'\nircSelfId=worker_{idx}_{secrets.token_hex(4)} session_nonce={idx * 919 + 17}'
        r = stream_chat(
            [
                {'role': 'system', 'content': base_sys + tail},
                {'role': 'user', 'content': f'Reply with OK_{idx} only.'},
            ],
            max_tokens=24,
        )
        mismatch_res.append({
            'idx': idx,
            'prompt_tokens': r['prompt_tokens'],
            'cached_tokens': r['cached_tokens'],
            'ttft_s': r['ttft_s'],
            'finish_reason': r['finish_reason'],
            'ok': (r['finish_reason'] == 'stop' and len(r['content']) > 0),
        })

    specs = []
    for i in range(4):
        code = f'K4XV2_{i}_' + secrets.token_hex(8).upper()
        fname = f'sub{i}.txt'
        (work_dir / fname).write_text(f'SUBAGENT_{i}_CODE={code}\n', encoding='utf-8')
        specs.append((i, fname, code))

    def run_one(idx: int, fname: str, expected: str):
        t0 = time.monotonic()
        p = subprocess.run([
            'omp', '--cwd', str(work_dir), '--model', f"{os.environ.get('INFER_OMP_PROVIDER', 'infer')}/{MODEL}",
            '--no-session', '--no-context-files', '--no-rules', '--no-title',
            '--no-tools', '--tools', 'read', '--offline', '--thinking', 'low',
            '--max-time', '60',
            '--system-prompt', 'Use the read tool once on the requested file and output only the code value.',
            '-p', f'Read {fname} using the read tool and return only the code value.',
        ], capture_output=True, text=True, timeout=75)
        wall = round(time.monotonic() - t0, 3)
        ok = (p.returncode == 0 and expected in p.stdout)
        return {
            'agent': idx,
            'file': fname,
            'rc': p.returncode,
            'exact_match': expected in p.stdout,
            'ok': ok,
            'wall_s': wall,
            'stderr_tail': p.stderr.strip()[-200:] if not ok else '',
        }

    t_all0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one, i, fn, code) for i, fn, code in specs]
        agents = [f.result() for f in futs]
    wall_all = round(time.monotonic() - t_all0, 3)
    sum_individual = round(sum(a['wall_s'] for a in agents), 3)
    overlap_ratio = round(wall_all / max(sum_individual, 1e-6), 4)
    overlap_ok = wall_all < 0.75 * sum_individual
    omp_ok = all(a['ok'] for a in agents) and overlap_ok
    mismatch_ok = all(m['ok'] for m in mismatch_res)
    return {
        'mismatch_probe': {
            'runs': mismatch_res,
            'passed': mismatch_ok,
        },
        'omp_4x': {
            'wall_all_s': wall_all,
            'sum_individual_s': sum_individual,
            'wall_over_sum_ratio': overlap_ratio,
            'overlap_ok': overlap_ok,
            'all_agents_ok': all(a['ok'] for a in agents),
            'passed': omp_ok,
            'agents': agents,
        },
        'passed': mismatch_ok and omp_ok,
    }


def main():
    os.umask(0o077)
    import hashlib
    rel_sha = hashlib.sha256(RELEASE_JSON.read_bytes()).hexdigest()
    run_dir = HERE / f'verify-4x128k-v2-live-{time.time_ns()}'
    run_dir.mkdir(mode=0o700)
    out = {
        'model': MODEL,
        'arm': 'mtp1-sp4-mq4all-bmtp1-kvk8v4-kvr16384-vr2304-pw13-pleram',
        'release': RELEASE_ID,
        'release_sha256': rel_sha,
        'work_dir': str(run_dir),
        'status': 'running',
    }
    require_shared_data_root()
    with CAMPAIGN_LOCK.open('rb') as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            print('Switching live to', MODEL, '...', flush=True)
            out['switch_to_4x_s'] = switch_local(MODEL, run_dir)

            slots = get_slots()
            argv = find_engine_argv()
            vram_idle_4x = gpu_free_mib()
            slots_ok = (
                isinstance(slots, list)
                and len(slots) == 4
                and {s['id'] for s in slots} == {0, 1, 2, 3}
                and all(s['n_ctx'] == 131072 and s['is_processing'] is False for s in slots)
            )
            argv_flags = {
                'conv_cache_slots_8': has_flag_pair(argv, '--conversation-cache-slots', '8'),
                'conv_cache_mib_12288': has_flag_pair(argv, '--conversation-cache-mib', '12288'),
                'conv_cache_min_free_8192': has_flag_pair(argv, '--conversation-cache-min-free-mib', '8192'),
                'vram_reserve_2304': has_flag_pair(argv, '--vram-reserve-mib', '2304'),
            }
            argv_ok = all(argv_flags.values())
            out['slots_and_argv_check'] = {
                'count': len(slots) if isinstance(slots, list) else -1,
                'slots': slots,
                'idle_vram_free_mib': vram_idle_4x,
                'argv_flags': argv_flags,
                'argv_ok': argv_ok,
                'slots_ok': slots_ok,
                'vram_ok': vram_idle_4x >= 1536,
                'passed': slots_ok and argv_ok and vram_idle_4x >= 1536,
            }
            print('SLOTS_AND_ARGV:', json.dumps(out['slots_and_argv_check']), flush=True)
            if not out['slots_and_argv_check']['passed']:
                raise RuntimeError('4-slot, argv, or idle VRAM check failed')

            with ResourceSampler() as mon:
                print('Running Live Check A (R1: 6 unique ~6.3K agents x 2 turns)...', flush=True)
                out['check_a_r1'] = run_check_a_r1()
                print('CHECK_A_R1:', json.dumps(out['check_a_r1']), flush=True)

                print('Running Live Check B (R2 auto-injection: 1 warm + 4 cold siblings)...', flush=True)
                out['check_b_r2_auto'] = run_check_b_r2_auto()
                print('CHECK_B_R2:', json.dumps(out['check_b_r2_auto']), flush=True)

                with tempfile.TemporaryDirectory(prefix='omp-4x128k-v2-', dir=run_dir) as td:
                    print('Running Live Check C (mismatch safety + 4x live omp)...', flush=True)
                    out['check_c_mismatch_and_omp'] = run_check_c_mismatch_and_omp(Path(td))
                    print('CHECK_C_OMP:', json.dumps(out['check_c_mismatch_and_omp']), flush=True)

            out['resources_during_live'] = {
                'min_free_vram_mib': mon.min_vram_mib,
                'min_avail_ram_gib': mon.min_ram_gib,
                'cgroup_swap_max_bytes': mon.swap_max,
                'samples': mon.samples,
                'vram_floor_ok': mon.min_vram_mib >= 1536,
                'ram_floor_ok': mon.min_ram_gib >= 8.0,
                'swap_zero_ok': mon.swap_max == 0,
            }
            print('RESOURCES_LIVE:', json.dumps(out['resources_during_live']), flush=True)

            out['live_passed'] = (
                out['slots_and_argv_check']['passed']
                and out['check_a_r1']['passed']
                and out['check_b_r2_auto']['passed']
                and out['check_c_mismatch_and_omp']['passed']
                and out['resources_during_live']['vram_floor_ok']
                and out['resources_during_live']['ram_floor_ok']
                and out['resources_during_live']['swap_zero_ok']
            )
            out['status'] = 'passed' if out['live_passed'] else 'failed'
        except BaseException as exc:
            out['status'] = 'error'
            out['error'] = repr(exc)
            raise
        finally:
            print('Restoring', FALLBACK, '...', flush=True)
            out['restore_s'] = switch_local(FALLBACK, run_dir)
            active = subprocess.check_output(
                ['systemctl', '--user', 'is-active', 'picker-local.service'], text=True
            ).strip()
            idle_p = subprocess.run(
                [sys.executable, '-B', str(APP / 'scripts/picker-local.py'), 'idle', FALLBACK],
                capture_output=True, text=True, timeout=20,
            )
            vram_restored = gpu_free_mib()
            out['restore_check'] = {
                'model': FALLBACK,
                'service_active': active,
                'idle_rc': idle_p.returncode,
                'vram_free_mib': vram_restored,
                'passed': (active == 'active' and idle_p.returncode == 0 and vram_restored >= 2500),
            }
            print('RESTORE_CHECK:', json.dumps(out['restore_check']), flush=True)
            RECEIPT.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
            print('Wrote receipt:', RECEIPT, flush=True)

    if not (out.get('live_passed') and out['restore_check']['passed']):
        sys.exit(1)


if __name__ == '__main__':
    main()
