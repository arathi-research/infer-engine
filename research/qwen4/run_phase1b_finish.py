#!/usr/bin/env python3
"""Finish Track A Phase 1B: e6-t8-p1-d2 check, 256K viable arms + 250K needle, and 65K/128K+OMP qualification of Track A winners."""
import fcntl
import http.client
import json
import os
import secrets
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from gpu_data_root import require_shared_data_root

HERE = Path(__file__).resolve().parent
STAGE = HERE / 'stage-v2'
sys.path[:0] = [str(STAGE), str(STAGE / 'scripts'), str(HERE)]
from coord import set_gpu_state, set_worker
from run_phase1b import needle_256k_test, run_compare, semantic_ok, summarize_run

RECEIPT = HERE / 'workers/lane1-phase1b-finish.json'


def qualify_128k(arm: str):
    """Run genuine OMP read-tool round trip + 65K & 128K exact-key needle retrieval on a 128K arm."""
    import compare_v2 as c2
    key = json.loads((Path.home() / '.config/strata/sglang-quality.json').read_text())['api_key']
    d = HERE / f'qualify128k-{time.time_ns()}'
    d.mkdir(mode=0o700)
    sel = c2.target(arm, 'qwen4-35b-a3b')
    out = {'arm': sel.arm, 'receipt_dir': str(d), 'passed': False, 'omp_tool': False, 'needles': []}

    def post(port, route, payload, timeout=240):
        with closing(http.client.HTTPConnection('127.0.0.1', port, timeout=timeout)) as conn:
            conn.request('POST', route, body=json.dumps(payload).encode(),
                         headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
            with conn.getresponse() as resp:
                assert resp.status == 200, f'{route} HTTP {resp.status}'
                return json.load(resp)

    require_shared_data_root()

    with c2.CAMPAIGN.open('rb') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = c2.live()
        c2.idle(original)
        set_gpu_state('switching', active_arm=sel.arm, current_run_id=d.name)
        try:
            c2.select(sel, d)
            set_gpu_state('qualifying', active_arm=sel.arm, current_run_id=d.name)
            # 1. Genuine OMP read-tool round trip
            word = secrets.token_hex(12)
            (d / 'lookup.txt').write_text('The release identifier is ' + word + '\n')
            cmd = [
                'omp', '--cwd', str(d), '--model', os.environ.get('INFER_OMP_PROVIDER', 'infer') + '/qwen4-35b-a3b',
                '--no-session', '--no-context-files', '--no-rules', '--no-title',
                '--no-tools', '--tools', 'read', '--offline', '--thinking', 'off',
                '--max-time', '60', '--system-prompt', 'You can read files. Answer concisely.',
                '-p', 'Read lookup.txt using the read tool. Return only the release identifier in the file.',
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=75)
            (d / 'omp.log').write_text(proc.stdout + '\n---STDERR---\n' + proc.stderr)
            out['omp_tool'] = (proc.returncode == 0 and word in proc.stdout)
            print(f'QUALIFY_OMP ({sel.arm}): ok={out["omp_tool"]}', flush=True)

            # 2. 65K & 128K needles
            for target in (65536, 128800):
                needle = secrets.token_hex(7)
                prefix = f'Archive {secrets.token_hex(3)}. The deployment verification key for Tern is {needle}.\n'
                tail = '\nEnd of archive. Return only the exact deployment verification key for Tern from the beginning of the archive.'
                block = 'Measurement complete; no changes were requested by the operator.\n'
                tok = lambda s: len(post(8080, '/tokenize', {'content': s}, timeout=60)['tokens'])
                n = (target - 40) // tok(block)
                make = lambda k: prefix + block * k + tail
                n += round((target - 40 - tok(make(n))) / tok(block))
                user = make(n)
                t0 = time.monotonic()
                v = post(8090, '/v1/chat/completions', {
                    'model': 'qwen4-35b-a3b',
                    'messages': [{'role': 'user', 'content': user}],
                    'temperature': 0, 'seed': 421, 'max_tokens': 64,
                    'cache_prompt': False,
                    'chat_template_kwargs': {'enable_thinking': False},
                }, timeout=240)
                wall = time.monotonic() - t0
                c = v['choices'][0]
                gpu_free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
                row = {
                    'target': target,
                    'prompt_tokens': v['usage']['prompt_tokens'],
                    'fresh_prompt_tokens': v['timings']['prompt_n'],
                    'prompt_tps': round(v['timings']['prompt_per_second'], 2),
                    'wall_s': round(wall, 2),
                    'gpu_free_mib': gpu_free,
                    'correct': c['message']['content'].strip() == needle and c['finish_reason'] == 'stop' and v['model'] == 'qwen4-35b-a3b',
                }
                out['needles'].append(row)
                print(f'QUALIFY_NEEDLE ({sel.arm}):', json.dumps(row), flush=True)

            out['passed'] = out['omp_tool'] and len(out['needles']) == 2 and all(
                r['correct'] and r['gpu_free_mib'] >= 1536 for r in out['needles']
            )
        except Exception as exc:
            out['error'] = repr(exc)
        finally:
            c2.restore(original, [sel], d)
            set_gpu_state('idle', active_arm=c2.live().arm)
    (d / 'qualified.json').write_text(json.dumps(out, indent=2) + '\n')
    return out


def main():
    os.umask(0o077)
    started = time.time()
    set_worker('lane1-phase1b-finish', status='running', pid=os.getpid())
    runs = []

    # 1. Test P-core pinning + t8 on MTP winner e6-t13-u512-d2
    r_mtp_p1 = run_compare('e6-t13-u512-d2', 'e6-t8-u512-p1-d2')
    runs.append(summarize_run('A5_e6_d2_t8_p1', r_mtp_p1))
    best_mtp = 'e6-t13-u512-d2'
    if r_mtp_p1['returncode'] == 0 and semantic_ok(r_mtp_p1['decision']):
        dec = r_mtp_p1['decision']
        if dec['rows'][1]['summary']['decode_tps'] > max(dec['rows'][0]['summary']['decode_tps'], dec['rows'][2]['summary']['decode_tps']):
            best_mtp = 'e6-t8-u512-p1-d2'

    # 2. Test viable 256K single-slot arms (>= 1536 MiB free VRAM)
    r_256_a = run_compare('e8-t13-u512-c262144-kvq8', 'e6-t13-u512-c262144-kvq8q4', model='qwen4-35b-a3b-256k')
    runs.append(summarize_run('A6_256k_e8_q8_vs_e6_q8q4', r_256_a))
    r_256_b = run_compare('e6-t13-u512-c262144-kvq8q4', 'e6-t13-u512-c262144-kvq4', model='qwen4-35b-a3b-256k')
    runs.append(summarize_run('A6_256k_e6_q8q4_vs_e6_q4', r_256_b))

    best_256k = None
    best_256k_tps = 0.0
    for r in (r_256_a, r_256_b):
        if r['returncode'] == 0 and semantic_ok(r['decision']):
            for idx, arm_name in ((0, r['control']), (1, r['candidate'])):
                tps = r['decision']['rows'][idx]['summary']['decode_tps']
                if tps > best_256k_tps:
                    best_256k_tps = tps
                    best_256k = arm_name

    # 3. 256K needle retrieval (128K & 250K) on best_256k
    needle_256k = needle_256k_test(best_256k) if best_256k else None

    # 4. Qualify BOTH Track A 128K finalists (best non-MTP e2-t8-u512-p1 and best MTP e6-*-d2)
    qual_non_mtp = qualify_128k('e2-t8-u512-p1')
    qual_mtp = qualify_128k(best_mtp)

    summary = {
        'status': 'completed',
        'elapsed_s': round(time.time() - started, 2),
        'best_non_mtp_arm': 'e2-t8-u512-p1',
        'best_mtp_arm': best_mtp,
        'best_256k_arm': best_256k,
        'runs': runs,
        'needle_256k': needle_256k,
        'qualify_non_mtp': qual_non_mtp,
        'qualify_mtp': qual_mtp,
    }
    RECEIPT.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    set_worker('lane1-phase1b-finish', status='completed', receipt=str(RECEIPT), best_mtp_arm=best_mtp, best_256k_arm=best_256k)
    set_gpu_state('idle')
    print('\nPHASE1B_FINISH_DONE ' + str(RECEIPT), flush=True)


if __name__ == '__main__':
    main()
