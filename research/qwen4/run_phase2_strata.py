#!/usr/bin/env python3
"""Phase 2 Head-to-Head Challenger Benchmark: qwen4-strata (128K & 256K) vs Track A llama-b12977 winners."""
import fcntl
import http.client
import json
import os
import secrets
import statistics
import subprocess
import sys
import threading
import time
from contextlib import closing
from pathlib import Path
from gpu_data_root import require_shared_data_root

HERE = (Path(os.environ.get('INFER_DATA_DIR', '/dev/null')) / 'qwen4-trial/optimization')
STAGE_V2 = HERE / 'stage-v2'
APP = Path.home() / 'app/infer-server'
sys.path[:0] = [str(STAGE_V2), str(Path.home() / 'dev/infer-server/scripts'), str(HERE)]
import compare_v2 as c2
import panel
from coord import set_gpu_state, set_worker

RECEIPT = HERE / 'workers/phase2-head-to-head.json'
KEY = json.loads((Path.home() / '.config/strata/sglang-quality.json').read_text())['api_key']


def read_gpu_free_mib():
    return int(subprocess.check_output(
        ['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True
    ).strip())


def read_mem_avail_gib():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) / 1048576.0
    return 0.0


def read_cgroup_swap():
    cg = subprocess.check_output(
        ['systemctl', '--user', 'show', 'picker-local.service', '-p', 'ControlGroup', '--value'], text=True
    ).strip()
    if not cg:
        return 0
    p = Path('/sys/fs/cgroup' + cg) / 'memory.swap.current'
    try:
        return int(p.read_text().strip())
    except OSError:
        return 0


class TelemetrySampler:
    def __init__(self):
        self.stop_evt = threading.Event()
        self.gpu_min = 999999
        self.ram_min = 999999.0
        self.swap_max = 0
        self.samples = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop_evt.is_set():
            try:
                self.gpu_min = min(self.gpu_min, read_gpu_free_mib())
                self.ram_min = min(self.ram_min, read_mem_avail_gib())
                self.swap_max = max(self.swap_max, read_cgroup_swap())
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

    def summary(self):
        return {
            'gpu_free_min_mib': self.gpu_min if self.samples else read_gpu_free_mib(),
            'host_available_min_gib': round(self.ram_min if self.samples else read_mem_avail_gib(), 2),
            'cgroup_swap_max_bytes': self.swap_max,
            'samples': self.samples,
            'floors_ok': (self.gpu_min >= 1536 and self.ram_min >= 8.0 and self.swap_max == 0) if self.samples else False,
        }


def switch_local(model, env_extra, log_dir):
    for attempt in range(3):
        stamp = str(time.monotonic_ns())
        env = dict(os.environ, PICKER_SELECTION_NS=stamp)
        env.pop('QWEN4_TRIAL_ARM', None)
        env.pop('QWEN4_STRATA_ARM', None)
        if env_extra:
            env.update(env_extra)
        logf = log_dir / f'switch-{model}-{stamp}.log'
        t0 = time.monotonic()
        with logf.open('xb') as log:
            p = subprocess.run([
                'flock', '-xn', '--close', str(APP / '.engine-state.switch.lock'),
                str(APP / 'scripts/switch-engine.sh'), '--switch-lease', 'local', model,
            ], env=env, stdout=log, stderr=subprocess.STDOUT, timeout=480)
        load_s = round(time.monotonic() - t0, 2)
        if p.returncode == 0:
            return load_s
        txt = logf.read_text(errors='replace')
        if attempt < 2 and '"phase": "picker-monitor"' in txt and '"status": "incomplete_observation"' in txt:
            time.sleep(1.5)
            continue
        raise RuntimeError(f'switch to {model} ({env_extra}) failed rc={p.returncode}:\n{txt[-1000:]}')


def sse_chat(model, messages, *, max_tokens=384, tools=None, extra=None, timeout=180):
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
    if tools is not None:
        body['tools'] = tools
    if extra:
        body.update(extra)
    with closing(http.client.HTTPConnection('127.0.0.1', 8090, timeout=timeout)) as conn:
        t0 = time.monotonic()
        conn.request('POST', '/v1/chat/completions', body=json.dumps(body).encode(), headers={
            'Authorization': 'Bearer ' + KEY,
            'Content-Type': 'application/json',
            'Connection': 'close',
        })
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode('utf-8', 'replace')
            raise RuntimeError(f'/v1/chat/completions HTTP {resp.status}: {err[:400]}')
        content, reasoning, fn_name, fn_args, call_id = [], [], [], [], []
        first = finish = usage = timings = None
        while True:
            line = resp.readline(65537)
            now = time.monotonic()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith(b':'):
                continue
            if not line.startswith(b'data:'):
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
                    if first is None:
                        first = now
                if delta.get('reasoning_content'):
                    reasoning.append(delta['reasoning_content'])
                    if first is None:
                        first = now
                for tc in delta.get('tool_calls') or []:
                    if tc.get('id'):
                        call_id.append(tc['id'])
                    fn = tc.get('function') or {}
                    if fn.get('name') or fn.get('arguments'):
                        if first is None:
                            first = now
                        fn_name.append(fn.get('name') or '')
                        fn_args.append(fn.get('arguments') or '')
                if ch.get('finish_reason') is not None:
                    finish = ch['finish_reason']
        wall_s = time.monotonic() - t0
    ttft_s = (first - t0) if first is not None else wall_s
    decode_s = max(wall_s - ttft_s, 1e-6)
    comp_toks = (usage or {}).get('completion_tokens', 0)
    prompt_toks = (usage or {}).get('prompt_tokens', 0)
    # Wall-clock decode tok/s from first visible token to stream end
    wall_decode_tps = ((comp_toks - 1) / decode_s) if comp_toks > 1 else (comp_toks / max(wall_s, 1e-6))
    wall_prefill_tps = (prompt_toks / max(ttft_s, 1e-6)) if prompt_toks else 0.0
    out = {
        'content': ''.join(content),
        'reasoning': ''.join(reasoning),
        'tool_name': ''.join(fn_name),
        'tool_args': ''.join(fn_args),
        'call_id': ''.join(call_id) or 'call_1',
        'finish': finish,
        'usage': usage,
        'timings': timings,
        'wall_s': round(wall_s, 4),
        'ttft_s': round(ttft_s, 4),
        'wall_decode_tps': round(wall_decode_tps, 2),
        'wall_prefill_tps': round(wall_prefill_tps, 2),
    }
    if timings and timings.get('predicted_per_second'):
        out['engine_decode_tps'] = round(timings['predicted_per_second'], 2)
    if timings and timings.get('prompt_per_second'):
        out['engine_prefill_tps'] = round(timings['prompt_per_second'], 2)
    return out


def make_filler_prompt(needle, approx_tokens):
    # Measured exact Qwen4 tokenizer length: 12 tokens per repeated block line.
    block = 'Measurement complete; no changes were requested by the operator.\n'
    prefix = f'Archive {secrets.token_hex(4)}. The deployment verification key for Tern is {needle}.\n'
    tail = '\nEnd of archive. Return only the exact deployment verification key for Tern from the beginning of the archive.'
    n_lines = max(1, (approx_tokens - 64) // 12)
    return prefix + (block * n_lines) + tail


def run_unified_panel(model, label, *, include_32k=True):
    """Run exact 164-case coding/tool suite + prose/code decode + 4K & 32K fresh prefill."""
    results = {'label': label, 'model': model, 'coding': [], 'passed_cases': 0, 'total_cases': 0}
    with TelemetrySampler() as mon:
        # 1. Four coding tasks (152 test cases)
        for task in panel.TASKS:
            name, _, prompt, _, _ = task
            r = sse_chat(model, [panel.message('user', panel.LANG + prompt)], max_tokens=384)
            ok, meta = panel.code_score(r['content'], task)
            results['coding'].append({
                'task': name, 'ok': ok, **meta,
                'ttft_s': r['ttft_s'], 'wall_decode_tps': r['wall_decode_tps'],
                'engine_decode_tps': r.get('engine_decode_tps'),
                'completion_tokens': (r['usage'] or {}).get('completion_tokens'),
            })
            results['passed_cases'] += meta.get('passed', 0)
            results['total_cases'] += meta['case_count']

        # 2. Tool call grant + continuation (12 test cases -> 164 total)
        r_tool = sse_chat(model, panel.TOOL_MESSAGES, max_tokens=256, tools=[panel.TOOL])
        tool_call_ok = False
        try:
            parsed_args = json.loads(r_tool['tool_args']) if r_tool['tool_args'] else {}
            tool_call_ok = (r_tool['tool_name'] == 'read_file' and parsed_args == {'path': 'policy.txt'})
        except Exception:
            tool_call_ok = False

        follow_msgs = list(panel.TOOL_MESSAGES) + [
            {
                'role': 'assistant',
                'content': None,
                'tool_calls': [{
                    'id': r_tool['call_id'],
                    'type': 'function',
                    'function': {'name': 'read_file', 'arguments': '{"path":"policy.txt"}'},
                }],
            },
            {'role': 'tool', 'tool_call_id': r_tool['call_id'], 'content': panel.POLICY},
        ]
        r_cont = sse_chat(model, follow_msgs, max_tokens=384, tools=[panel.TOOL])
        cont_ok, cont_meta = panel.code_score(r_cont['content'], panel.POLICY_TASK)
        results['passed_cases'] += cont_meta.get('passed', 0)
        results['total_cases'] += cont_meta['case_count']
        results['tool'] = {
            'grant_ok': tool_call_ok,
            'cont_ok': cont_ok,
            **cont_meta,
            'grant_ttft_s': r_tool['ttft_s'],
            'cont_decode_tps': r_cont['wall_decode_tps'],
        }

        # 3. Prose vs Code decode (~260 tokens each)
        r_prose = sse_chat(
            model,
            [panel.message('user', f'Run {secrets.token_hex(3)}. Explain how a B-tree handles page splits during concurrent reads and writes in about 220 words of clear technical prose. No bullet lists.')],
            max_tokens=320,
        )
        r_code = sse_chat(
            model,
            [panel.message('user', f'Run {secrets.token_hex(3)}. Write a clean, self-contained Python 3 implementation of a thread-safe LRU cache with TTL expiration and O(1) get/put operations using a doubly linked list. Output code only.')],
            max_tokens=320,
        )
        results['prose_decode'] = {
            'wall_decode_tps': r_prose['wall_decode_tps'],
            'engine_decode_tps': r_prose.get('engine_decode_tps'),
            'ttft_s': r_prose['ttft_s'],
            'completion_tokens': (r_prose['usage'] or {}).get('completion_tokens'),
        }
        results['code_decode'] = {
            'wall_decode_tps': r_code['wall_decode_tps'],
            'engine_decode_tps': r_code.get('engine_decode_tps'),
            'ttft_s': r_code['ttft_s'],
            'completion_tokens': (r_code['usage'] or {}).get('completion_tokens'),
        }

        # 4. Fresh 4K prefill + needle retrieval
        needle4 = secrets.token_hex(7)
        r_4k = sse_chat(model, [panel.message('user', make_filler_prompt(needle4, 4096))], max_tokens=32, timeout=180)
        got4 = r_4k['content'].strip().strip('`').strip()
        results['prefill_4k'] = {
            'prompt_tokens': (r_4k['usage'] or {}).get('prompt_tokens'),
            'ttft_s': r_4k['ttft_s'],
            'wall_prefill_tps': r_4k['wall_prefill_tps'],
            'engine_prefill_tps': r_4k.get('engine_prefill_tps'),
            'needle_ok': (got4 == needle4),
        }

        # 5. Fresh 32K prefill + needle retrieval
        if include_32k:
            needle32 = secrets.token_hex(7)
            r_32k = sse_chat(model, [panel.message('user', make_filler_prompt(needle32, 32768))], max_tokens=32, timeout=240)
            got32 = r_32k['content'].strip().strip('`').strip()
            results['prefill_32k'] = {
                'prompt_tokens': (r_32k['usage'] or {}).get('prompt_tokens'),
                'ttft_s': r_32k['ttft_s'],
                'wall_prefill_tps': r_32k['wall_prefill_tps'],
                'engine_prefill_tps': r_32k.get('engine_prefill_tps'),
                'needle_ok': (got32 == needle32),
            }

    results['memory'] = mon.summary()
    decode_vals = [x['wall_decode_tps'] for x in results['coding']] + [
        results['tool']['cont_decode_tps'],
        results['prose_decode']['wall_decode_tps'],
        results['code_decode']['wall_decode_tps'],
    ]
    ttft_vals = [x['ttft_s'] for x in results['coding']] + [results['tool']['grant_ttft_s']]
    results['summary'] = {
        'coding_cases': f"{results['passed_cases']}/{results['total_cases']}",
        'all_correct': (results['passed_cases'] == results['total_cases'] and results['tool']['grant_ok'] and results['prefill_4k']['needle_ok']),
        'median_decode_tps': round(statistics.median(decode_vals), 2),
        'prose_decode_tps': results['prose_decode']['wall_decode_tps'],
        'code_decode_tps': results['code_decode']['wall_decode_tps'],
        'median_ttft_s': round(statistics.median(ttft_vals), 4),
        'prefill_4k_tps': results['prefill_4k']['wall_prefill_tps'],
        'prefill_4k_ttft_s': results['prefill_4k']['ttft_s'],
        'prefill_32k_tps': results['prefill_32k']['wall_prefill_tps'] if include_32k else None,
        'prefill_32k_ttft_s': results['prefill_32k']['ttft_s'] if include_32k else None,
        'gpu_free_min_mib': results['memory']['gpu_free_min_mib'],
        'floors_ok': results['memory']['floors_ok'],
    }
    print(f"PANEL_SUMMARY [{label}]:", json.dumps(results['summary']), flush=True)
    return results


def run_long_needles(model, targets):
    rows = []
    for target in targets:
        needle = secrets.token_hex(7)
        prompt = make_filler_prompt(needle, target)
        t0 = time.monotonic()
        r = sse_chat(model, [panel.message('user', prompt)], max_tokens=48, timeout=360)
        gpu_free = read_gpu_free_mib()
        got = r['content'].strip().strip('`').strip()
        row = {
            'target': target,
            'prompt_tokens': (r['usage'] or {}).get('prompt_tokens'),
            'ttft_s': r['ttft_s'],
            'wall_s': round(time.monotonic() - t0, 2),
            'wall_prefill_tps': r['wall_prefill_tps'],
            'gpu_free_mib': gpu_free,
            'expected': needle,
            'got': r['content'].strip(),
            'exact_ok': (got == needle),
        }
        rows.append(row)
        print(f"NEEDLE [{model} @ {target}]:", json.dumps(row), flush=True)
    return rows


def run_omp_and_efforts(model, work_dir):
    # 1. Genuine OMP read-tool round trip
    word = secrets.token_hex(12)
    (work_dir / 'lookup.txt').write_text('The release identifier is ' + word + '\n')
    cmd = [
        'omp', '--cwd', str(work_dir), '--model', f"{os.environ.get('INFER_OMP_PROVIDER', 'infer')}/{model}",
        '--no-session', '--no-context-files', '--no-rules', '--no-title',
        '--no-tools', '--tools', 'read', '--offline', '--thinking', 'off',
        '--max-time', '60', '--system-prompt', 'You can read files. Answer concisely.',
        '-p', 'Read lookup.txt using the read tool. Return only the release identifier in the file.',
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=75)
    omp_tool_ok = (proc.returncode == 0 and word in proc.stdout)
    print(f"OMP_TOOL [{model}]: ok={omp_tool_ok}", flush=True)

    # 2. 4-level Qwen4 reasoning effort smoke test (API + OMP)
    efforts = []
    for lvl, api_extra, omp_lvl in [
        ('off', {'chat_template_kwargs': {'enable_thinking': False}}, 'off'),
        ('low', {'reasoning_effort': 'low'}, 'low'),
        ('high', {'reasoning_effort': 'high'}, 'high'),
        ('xhigh', {'reasoning_effort': 'xhigh'}, 'xhigh'),
    ]:
        # Direct API check
        body = {
            'model': model,
            'messages': [{'role': 'user', 'content': 'A rectangle has perimeter 46 and area 120. Find its integer side lengths. Reply concisely with the two integers.'}],
            'temperature': 0,
            'max_tokens': 1024,
            **api_extra,
        }
        with closing(http.client.HTTPConnection('127.0.0.1', 8090, timeout=120)) as conn:
            conn.request('POST', '/v1/chat/completions', body=json.dumps(body).encode(), headers={
                'Authorization': 'Bearer ' + KEY, 'Content-Type': 'application/json',
            })
            resp = conn.getresponse()
            raw = resp.read().decode('utf-8', 'replace')
            api_ok = False
            rc_len = 0
            ct = ''
            if resp.status == 200:
                j = json.loads(raw)
                msg = j['choices'][0]['message']
                rc_len = len(msg.get('reasoning_content') or '')
                ct = (msg.get('content') or '').strip()
                has_ans = ('8' in ct and '15' in ct)
                api_ok = has_ans and ((rc_len == 0) if lvl == 'off' else (rc_len > 0))

        # OMP CLI check
        p_omp = subprocess.run([
            'omp', '--cwd', str(work_dir), '--model', f"{os.environ.get('INFER_OMP_PROVIDER', 'infer')}/{model}",
            '--no-session', '--no-context-files', '--no-rules', '--no-title',
            '--no-tools', '--offline', '--thinking', omp_lvl,
            '--max-time', '60', '-p', 'What is 19 * 21? Reply with the integer.',
        ], capture_output=True, text=True, timeout=75)
        omp_ok = (p_omp.returncode == 0 and '399' in p_omp.stdout)
        row = {'level': lvl, 'api_ok': api_ok, 'api_rc_len': rc_len, 'omp_ok': omp_ok}
        efforts.append(row)
        print(f"EFFORT_CHECK [{model} / {lvl}]:", json.dumps(row), flush=True)

    return {'omp_tool_ok': omp_tool_ok, 'efforts': efforts, 'all_passed': omp_tool_ok and all(e['api_ok'] and e['omp_ok'] for e in efforts)}


def main():
    os.umask(0o077)
    started = time.time()
    d = HERE / f'phase2-head2head-{time.time_ns()}'
    d.mkdir(mode=0o700)
    set_worker('phase2-head-to-head', status='running', pid=os.getpid(), receipt=str(RECEIPT))

    out = {'status': 'running', 'work_dir': str(d), 'strata_128k_arms': [], 'aba_128k': {}, 'track_a_non_mtp_ref': None,
           'strata_128k_qual': None, 'strata_256k_arms': [], 'strata_256k_needles': None, 'track_a_256k_ref': None}

    require_shared_data_root()

    with c2.CAMPAIGN.open('rb') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = c2.live()
        c2.idle(original)
        try:
            # --- P1-P3: Strata 128K sweep (MTP off, MTP on, MTP on + --mtp-q4 all) ---
            strata_arms = [
                ('strata128_mtp0', 'mtp0-kvint8-vr2048-pw13-pleram'),
                ('strata128_mtp1_sp4', 'mtp1-sp4-kvint8-vr2048-pw13-pleram'),
                ('strata128_mtp1_sp4_mq4all', 'mtp1-sp4-mq4all-kvint8-vr2048-pw13-pleram'),
            ]
            best_strata_arm = None
            best_strata_tps = 0.0
            for lbl, sarm in strata_arms:
                set_gpu_state('switching', active_arm=f'qwen4-strata:{sarm}', current_run_id=d.name)
                try:
                    load_s = switch_local('qwen4-strata', {'QWEN4_STRATA_ARM': sarm}, d)
                    set_gpu_state('scoring', active_arm=f'qwen4-strata:{sarm}', current_run_id=d.name)
                    res = run_unified_panel('qwen4-strata', lbl, include_32k=True)
                    res['arm'] = sarm
                    res['load_s'] = load_s
                    out['strata_128k_arms'].append(res)
                    if res['summary']['all_correct'] and res['summary']['floors_ok'] and res['summary']['median_decode_tps'] > best_strata_tps:
                        best_strata_tps = res['summary']['median_decode_tps']
                        best_strata_arm = sarm
                except Exception as exc:
                    print(f'STRATA_128K_ERR [{lbl}]: {exc}', flush=True)
                    out['strata_128k_arms'].append({'label': lbl, 'arm': sarm, 'error': str(exc)})

            out['best_strata_128k_arm'] = best_strata_arm

            # --- P5: Qualify best Strata 128K (65K & 128K needles + OMP read tool + 4 efforts) ---
            if best_strata_arm:
                set_gpu_state('switching', active_arm=f'qwen4-strata:{best_strata_arm}', current_run_id=d.name)
                switch_local('qwen4-strata', {'QWEN4_STRATA_ARM': best_strata_arm}, d)
                set_gpu_state('qualifying', active_arm=f'qwen4-strata:{best_strata_arm}', current_run_id=d.name)
                needles_128 = run_long_needles('qwen4-strata', [65536, 128000])
                omp_eff = run_omp_and_efforts('qwen4-strata', d)
                out['strata_128k_qual'] = {
                    'arm': best_strata_arm,
                    'needles': needles_128,
                    'omp_and_efforts': omp_eff,
                    'passed': omp_eff['all_passed'] and all(r['exact_ok'] and r['gpu_free_mib'] >= 1536 for r in needles_128),
                }

            # --- P4: True A/B/A Head-to-Head (Track A e6-t8-u512-p1-d2 vs Best Strata 128K) ---
            if best_strata_arm:
                set_gpu_state('switching', active_arm='e6-t8-u512-p1-d2', current_run_id=d.name)
                load_a1 = switch_local('qwen4-35b-a3b', {'QWEN4_TRIAL_ARM': 'e6-t8-u512-p1-d2'}, d)
                set_gpu_state('scoring', active_arm='e6-t8-u512-p1-d2', current_run_id=d.name)
                res_a1 = run_unified_panel('qwen4-35b-a3b', 'ABA_A1_trackA_e6_t8_p1_d2', include_32k=True)
                res_a1['load_s'] = load_a1

                set_gpu_state('switching', active_arm=f'qwen4-strata:{best_strata_arm}', current_run_id=d.name)
                load_b = switch_local('qwen4-strata', {'QWEN4_STRATA_ARM': best_strata_arm}, d)
                set_gpu_state('scoring', active_arm=f'qwen4-strata:{best_strata_arm}', current_run_id=d.name)
                res_b = run_unified_panel('qwen4-strata', f'ABA_B_strata_{best_strata_arm}', include_32k=True)
                res_b['load_s'] = load_b

                set_gpu_state('switching', active_arm='e6-t8-u512-p1-d2', current_run_id=d.name)
                load_a2 = switch_local('qwen4-35b-a3b', {'QWEN4_TRIAL_ARM': 'e6-t8-u512-p1-d2'}, d)
                set_gpu_state('scoring', active_arm='e6-t8-u512-p1-d2', current_run_id=d.name)
                res_a2 = run_unified_panel('qwen4-35b-a3b', 'ABA_A2_trackA_e6_t8_p1_d2', include_32k=True)
                res_a2['load_s'] = load_a2

                out['aba_128k'] = {'A1': res_a1, 'B': res_b, 'A2': res_a2}

            # Also collect Track A non-MTP winner (e2-t8-u512-p1) on the exact same unified panel (incl. 32K prefill)
            set_gpu_state('switching', active_arm='e2-t8-u512-p1', current_run_id=d.name)
            load_non = switch_local('qwen4-35b-a3b', {'QWEN4_TRIAL_ARM': 'e2-t8-u512-p1'}, d)
            set_gpu_state('scoring', active_arm='e2-t8-u512-p1', current_run_id=d.name)
            res_non = run_unified_panel('qwen4-35b-a3b', 'TrackA_nonMTP_e2_t8_p1', include_32k=True)
            res_non['load_s'] = load_non
            out['track_a_non_mtp_ref'] = res_non

            # --- P6: 256K Head-to-Head (Track A 256K vs Strata 256K) ---
            set_gpu_state('switching', active_arm='e6-t13-u512-c262144-kvq8q4', current_run_id=d.name)
            load_a256 = switch_local('qwen4-35b-a3b-256k', {'QWEN4_TRIAL_ARM': 'e6-t13-u512-c262144-kvq8q4'}, d)
            set_gpu_state('scoring', active_arm='e6-t13-u512-c262144-kvq8q4', current_run_id=d.name)
            res_a256 = run_unified_panel('qwen4-35b-a3b-256k', 'TrackA_256k_e6_kvq8q4', include_32k=True)
            res_a256['load_s'] = load_a256
            out['track_a_256k_ref'] = res_a256

            best_strata_256 = None
            best_strata_256_tps = 0.0
            for lbl, sarm in [
                ('strata256_mtp1_kvk8v4', 'mtp1-sp4-kvk8v4-vr2048-pw13-pleram'),
                ('strata256_mtp1_kvq4', 'mtp1-sp4-kvq4_0-vr2048-pw13-pleram'),
            ]:
                set_gpu_state('switching', active_arm=f'qwen4-strata-256k:{sarm}', current_run_id=d.name)
                try:
                    load_s = switch_local('qwen4-strata-256k', {'QWEN4_STRATA_ARM': sarm}, d)
                    set_gpu_state('scoring', active_arm=f'qwen4-strata-256k:{sarm}', current_run_id=d.name)
                    res = run_unified_panel('qwen4-strata-256k', lbl, include_32k=True)
                    res['arm'] = sarm
                    res['load_s'] = load_s
                    out['strata_256k_arms'].append(res)
                    if res['summary']['all_correct'] and res['summary']['floors_ok'] and res['summary']['median_decode_tps'] > best_strata_256_tps:
                        best_strata_256_tps = res['summary']['median_decode_tps']
                        best_strata_256 = sarm
                except Exception as exc:
                    print(f'STRATA_256K_ERR [{lbl}]: {exc}', flush=True)
                    out['strata_256k_arms'].append({'label': lbl, 'arm': sarm, 'error': str(exc)})

            out['best_strata_256k_arm'] = best_strata_256
            if best_strata_256:
                set_gpu_state('switching', active_arm=f'qwen4-strata-256k:{best_strata_256}', current_run_id=d.name)
                switch_local('qwen4-strata-256k', {'QWEN4_STRATA_ARM': best_strata_256}, d)
                set_gpu_state('qualifying', active_arm=f'qwen4-strata-256k:{best_strata_256}', current_run_id=d.name)
                needles_256 = run_long_needles('qwen4-strata-256k', [128000, 250000])
                out['strata_256k_needles'] = {
                    'arm': best_strata_256,
                    'needles': needles_256,
                    'passed': all(r['exact_ok'] and r['gpu_free_mib'] >= 1536 for r in needles_256),
                }

            out['status'] = 'completed'
        except Exception as exc:
            out['status'] = 'failed'
            out['error'] = repr(exc)
            raise
        finally:
            # --- P7: Always restore cleanly back to qwen4-35b-a3b (e4-t13-u256) ---
            set_gpu_state('switching', active_arm=original.arm, current_run_id=d.name + '-restore')
            switch_local(original.model, {'QWEN4_TRIAL_ARM': original.arm} if original.arm else None, d)
            set_gpu_state('idle', active_arm=original.arm)
            out['elapsed_s'] = round(time.time() - started, 2)
            out['restored_to'] = {'model': original.model, 'arm': original.arm}
            RECEIPT.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
            set_worker('phase2-head-to-head', status=out['status'], receipt=str(RECEIPT))
            print('\nPHASE2_DONE ' + str(RECEIPT), flush=True)


if __name__ == '__main__':
    main()
