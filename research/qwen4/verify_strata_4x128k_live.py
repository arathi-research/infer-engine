#!/usr/bin/env python3
"""End-to-end live verification of sealed qwen4-strata-4x128k release on infer."""
import concurrent.futures
import fcntl
import http.client
import json
import os
import secrets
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
RECEIPT = HERE / 'workers/strata-4x128k-live-verify.json'
MODEL = 'qwen4-strata-4x128k'
FALLBACK = 'qwen4-35b-a3b'


def gpu_free_mib() -> int:
    return int(subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'],
        text=True,
    ).strip())


def cgroup_swap_bytes() -> int:
    cg = subprocess.check_output(
        ['systemctl', '--user', 'show', 'picker-local.service', '-p', 'ControlGroup', '--value'],
        text=True,
    ).strip()
    if not cg:
        return 0
    try:
        return int((Path('/sys/fs/cgroup' + cg) / 'memory.swap.current').read_text().strip())
    except OSError:
        return 0


class VramSampler:
    def __init__(self):
        self.stop = threading.Event()
        self.min_mib = 999999
        self.swap_max = 0
        self.samples = 0
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.stop.is_set():
            try:
                self.min_mib = min(self.min_mib, gpu_free_mib())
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


def run_4x_omp_parallel(work_dir: Path):
    specs = []
    for i in range(4):
        code = f'K4X{i}_' + secrets.token_hex(8).upper()
        fname = f'sub{i}.txt'
        (work_dir / fname).write_text(f'SUBAGENT_{i}_CODE={code}\n', encoding='utf-8')
        specs.append((i, fname, code))

    def run_one(idx: int, fname: str, expected: str):
        t0 = time.monotonic()
        p = subprocess.run([
            'omp', '--cwd', str(work_dir), '--model', f"{os.environ.get('INFER_OMP_PROVIDER', 'infer')}/{MODEL}",
            '--no-session', '--no-context-files', '--no-rules', '--no-title',
            '--no-tools', '--tools', 'read', '--offline', '--thinking', 'low',
            '--max-time', '60', '--system-prompt', 'Use the read tool once on the requested file and output only the code value.',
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
    all_ok = all(a['ok'] for a in agents) and overlap_ok
    return {
        'wall_all_s': wall_all,
        'sum_individual_s': sum_individual,
        'wall_over_sum_ratio': overlap_ratio,
        'overlap_ok': overlap_ok,
        'all_agents_ok': all(a['ok'] for a in agents),
        'passed': all_ok,
        'agents': agents,
    }


def run_efforts_api_smoke():
    results = []
    for lvl, extra in [
        ('off', {'chat_template_kwargs': {'enable_thinking': False}}),
        ('low', {'reasoning_effort': 'low'}),
        ('high', {'reasoning_effort': 'high'}),
        ('xhigh', {'reasoning_effort': 'xhigh'}),
    ]:
        body = {
            'model': MODEL,
            'messages': [{
                'role': 'user',
                'content': 'A rectangle has perimeter 46 and area 120. Find its integer side lengths. Reply concisely with the two integers.',
            }],
            'temperature': 0,
            'max_tokens': 1024,
            **extra,
        }
        t0 = time.monotonic()
        with closing(http.client.HTTPConnection('127.0.0.1', 8090, timeout=120)) as conn:
            conn.request('POST', '/v1/chat/completions', body=json.dumps(body).encode(), headers={
                'Authorization': 'Bearer ' + KEY,
                'Content-Type': 'application/json',
                'Connection': 'close',
            })
            resp = conn.getresponse()
            raw = resp.read().decode('utf-8', 'replace')
        dt = round(time.monotonic() - t0, 3)
        api_ok = False
        rc_len = 0
        finish = None
        usage = {}
        ct = ''
        if resp.status == 200:
            j = json.loads(raw)
            choice = j['choices'][0]
            msg = choice['message']
            finish = choice.get('finish_reason')
            rc = msg.get('reasoning_content') or ''
            rc_len = len(rc)
            ct = (msg.get('content') or '').strip()
            usage = j.get('usage') or {}
            has_ans = ('8' in ct and '15' in ct)
            reasoning_ok = (rc_len == 0) if lvl == 'off' else (rc_len > 0)
            api_ok = (j.get('model') == MODEL and finish == 'stop' and has_ans and reasoning_ok)
        row = {
            'level': lvl,
            'http_status': resp.status,
            'finish_reason': finish,
            'reasoning_chars': rc_len,
            'completion_tokens': usage.get('completion_tokens'),
            'content_preview': ct[:120],
            'answer_ok': ('8' in ct and '15' in ct),
            'passed': api_ok,
            'wall_s': dt,
        }
        results.append(row)
        print('EFFORT_API:', json.dumps(row), flush=True)
    return {'levels': results, 'all_passed': all(r['passed'] for r in results)}


def main():
    os.umask(0o077)
    run_dir = HERE / f'verify-4x128k-live-{time.time_ns()}'
    run_dir.mkdir(mode=0o700)
    out = {
        'model': MODEL,
        'arm': 'mtp1-sp4-mq4all-bmtp1-kvk8v4-kvr16384-vr2200-pw13-pleram',
        'release': 'picker-qwen4-strata-4x128k-v1',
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
            vram_idle_4x = gpu_free_mib()
            slots_ok = (
                isinstance(slots, list)
                and len(slots) == 4
                and {s['id'] for s in slots} == {0, 1, 2, 3}
                and all(s['n_ctx'] == 131072 and s['is_processing'] is False for s in slots)
            )
            out['slots_check'] = {
                'count': len(slots) if isinstance(slots, list) else -1,
                'slots': slots,
                'idle_vram_free_mib': vram_idle_4x,
                'vram_ok': vram_idle_4x >= 1536,
                'slots_ok': slots_ok,
                'passed': slots_ok and vram_idle_4x >= 1536,
            }
            print('SLOTS_CHECK:', json.dumps(out['slots_check']), flush=True)
            if not out['slots_check']['passed']:
                raise RuntimeError('4-slot or VRAM floor check failed')

            with VramSampler() as mon:
                with tempfile.TemporaryDirectory(prefix='omp-4x128k-', dir=run_dir) as td:
                    print('Running 4x simultaneous live omp subagents ...', flush=True)
                    out['parallel_4x_omp'] = run_4x_omp_parallel(Path(td))
                    print('PARALLEL_4X_OMP:', json.dumps(out['parallel_4x_omp']), flush=True)

                print('Running 4-tier reasoning effort API smoke test ...', flush=True)
                out['efforts_api'] = run_efforts_api_smoke()

            out['vram_during_live'] = {
                'min_free_mib': mon.min_mib,
                'cgroup_swap_max_bytes': mon.swap_max,
                'samples': mon.samples,
                'vram_floor_ok': mon.min_mib >= 1536,
                'swap_zero_ok': mon.swap_max == 0,
            }
            print('VRAM_LIVE:', json.dumps(out['vram_during_live']), flush=True)

            out['live_passed'] = (
                out['slots_check']['passed']
                and out['parallel_4x_omp']['passed']
                and out['efforts_api']['all_passed']
                and out['vram_during_live']['vram_floor_ok']
                and out['vram_during_live']['swap_zero_ok']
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
