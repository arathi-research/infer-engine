#!/usr/bin/env python3
"""Track A Phase 1B serialized GPU campaign runner (uses sealed picker-qwen4-tuning-v2 & compare_v2.py)."""
import concurrent.futures
import fcntl
import hashlib
import http.client
import json
import os
import secrets
import statistics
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

LEDGER = HERE / 'ledger.jsonl'
RECEIPT = HERE / 'workers/lane1-phase1b.json'


def append_ledger(compare_dir: Path):
    existing = set()
    if LEDGER.exists():
        for line in LEDGER.read_text(encoding='utf-8').splitlines():
            if line.strip():
                try:
                    existing.add(json.loads(line).get('receipt'))
                except Exception:
                    pass
    with LEDGER.open('a', encoding='utf-8') as out:
        for tag in ('A1', 'B', 'A2'):
            p = compare_dir / f'{tag}.json'
            if not p.exists():
                continue
            rel = f'{compare_dir.name}/{tag}.json'
            if rel in existing:
                continue
            raw = p.read_bytes()
            doc = json.loads(raw)
            row = {
                'receipt': rel,
                'stage': doc.get('stage'),
                'error': doc.get('error'),
                'sha256': hashlib.sha256(raw).hexdigest(),
                'invocation': doc.get('invocation'),
                'model': doc.get('model'),
                'arm': doc.get('arm'),
                'summary': doc.get('summary'),
            }
            out.write(json.dumps(row) + '\n')


def run_compare(control: str, candidate: str, *, model: str = 'qwen4-35b-a3b', np: int | None = None):
    print(f'\n=== PHASE 1B COMPARE ({model}{f" np={np}" if np else ""}): {control} vs {candidate} ===', flush=True)
    cmd = [sys.executable, '-B', str(STAGE / 'compare_v2.py'), '--model', model]
    if np is not None:
        cmd += ['--np', str(np)]
    cmd += [control, candidate]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout, flush=True)
    receipt_dir = None
    for line in proc.stdout.splitlines():
        if line.startswith('receipts '):
            receipt_dir = Path(line.split(' ', 1)[1].strip())
    if receipt_dir and receipt_dir.exists():
        append_ledger(receipt_dir)
    decision = None
    if receipt_dir and (receipt_dir / 'decision.json').exists():
        decision = json.loads((receipt_dir / 'decision.json').read_text(encoding='utf-8'))
    return {
        'model': model,
        'np': np,
        'control': control,
        'candidate': candidate,
        'returncode': proc.returncode,
        'receipt_dir': str(receipt_dir) if receipt_dir else None,
        'decision': decision,
        'tail': proc.stdout.splitlines()[-10:],
    }


def semantic_ok(dec):
    if not dec:
        return False
    rows = dec.get('rows', [])
    if len(rows) != 3:
        return False
    sums = [r['summary'] for r in rows]
    if not all(s.get('correct') for s in sums):
        return False
    return all(s.get('semantic_fingerprints') == sums[0].get('semantic_fingerprints') for s in sums)


def beats(dec, metric=None, require_secondary=True):
    if not semantic_ok(dec):
        return False
    m = dec['metrics']
    key = metric or dec['primary']
    g = m[key]
    ok = g['worst_gain'] > max(0.01, g['noise'])
    if require_secondary:
        ok = ok and all(v['secondary_ok'] for v in m.values())
    return ok


def summarize_run(label, r):
    dec = r['decision']
    return {
        'label': label,
        'model': r['model'],
        'np': r['np'],
        'control': r['control'],
        'candidate': r['candidate'],
        'returncode': r['returncode'],
        'receipt_dir': r['receipt_dir'],
        'passed_strict': dec['passed'] if dec else False,
        'semantic_ok': semantic_ok(dec),
        'metrics': dec['metrics'] if dec else None,
        'ctrl_a1': dec['rows'][0]['summary'] if dec else None,
        'cand_summary': dec['rows'][1]['summary'] if dec else None,
        'cand_memory': dec['rows'][1]['memory'] if dec else None,
        'ctrl_a2': dec['rows'][2]['summary'] if dec else None,
        'tail': r['tail'],
    }


def concurrent_2slot_test(arm: str):
    """Verify two real 131072-token slots on -np 2 and benchmark 2 concurrent coding requests."""
    import compare_v2 as c2
    key = json.loads((Path.home() / '.config/strata/sglang-quality.json').read_text())['api_key']
    d = HERE / f'concurrent-np2-{time.time_ns()}'
    d.mkdir(mode=0o700)
    sel = c2.target(arm, 'qwen4-35b-a3b', np=2)
    out = {'arm': sel.arm, 'receipt_dir': str(d), 'passed': False}
    require_shared_data_root()
    with c2.CAMPAIGN.open('rb') as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = c2.live()
        c2.idle(original)
        set_gpu_state('switching', active_arm=sel.arm, current_run_id=d.name)
        try:
            c2.select(sel, d)
            # Check /slots directly via panel client
            client = c2.panel_for(sel).Client()
            slots = client.native('/slots')
            out['slots'] = [{'id': s['id'], 'n_ctx': s['n_ctx'], 'is_processing': s['is_processing']} for s in slots]
            assert len(slots) == 2 and all(s['n_ctx'] == 131072 for s in slots), f'unexpected slots: {slots}'
            set_gpu_state('scoring', active_arm=sel.arm, current_run_id=d.name)
            prompts = [
                'Return only a Python function f1(a, b) returning the sum of integers from min(a,b) to max(a,b) inclusive using arithmetic progression formula. No commentary.',
                'Return only a Python function f2(n) returning max(0, n*n - 3*n + 2) for integer n. No commentary.',
            ]
            def one(idx, prompt):
                t0 = time.monotonic()
                body = json.dumps({
                    'model': 'qwen4-35b-a3b',
                    'messages': [{'role': 'user', 'content': prompt}],
                    'temperature': 0,
                    'seed': 173 + idx,
                    'max_tokens': 256,
                    'stream': True,
                    'stream_options': {'include_usage': True},
                    'cache_prompt': False,
                    'chat_template_kwargs': {'enable_thinking': False},
                }).encode()
                with closing(http.client.HTTPConnection('127.0.0.1', 8090, timeout=90)) as conn:
                    conn.request('POST', '/v1/chat/completions', body=body,
                                 headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'Connection': 'close'})
                    with conn.getresponse() as resp:
                        assert resp.status == 200, f'HTTP {resp.status}'
                        first = None; text = []; timings = None; usage = None
                        for raw in resp:
                            s = raw.strip()
                            if not s.startswith(b'data:'):
                                continue
                            pl = s[5:].strip()
                            if pl == b'[DONE]':
                                break
                            ev = json.loads(pl)
                            if ev.get('timings'): timings = ev['timings']
                            if ev.get('usage'): usage = ev['usage']
                            for ch in ev.get('choices') or []:
                                c = (ch.get('delta') or {}).get('content')
                                if c:
                                    if first is None: first = time.monotonic()
                                    text.append(c)
                        wall = time.monotonic() - t0
                        return {'idx': idx, 'wall_s': round(wall, 3), 'ttft_s': round(first - t0, 3) if first else None,
                                'completion_tokens': usage['completion_tokens'] if usage else 0,
                                'predicted_tps': timings['predicted_per_second'] if timings else 0.0,
                                'has_def': f'def f{idx+1}(' in ''.join(text)}
            t_all0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                futs = [ex.submit(one, i, p) for i, p in enumerate(prompts)]
                res = [fu.result() for fu in futs]
            wall_all = time.monotonic() - t_all0
            gpu_free = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
            total_tok = sum(r['completion_tokens'] for r in res)
            out.update(
                passed=all(r['has_def'] for r in res) and gpu_free >= 1536,
                wall_both_s=round(wall_all, 3),
                aggregate_tps=round(total_tok / wall_all, 2) if wall_all > 0 else 0.0,
                gpu_free_mib=gpu_free,
                clients=res,
            )
        except Exception as exc:
            out['error'] = repr(exc)
        finally:
            c2.restore(original, [sel], d)
            set_gpu_state('idle', active_arm=c2.live().arm)
    (d / 'concurrent.json').write_text(json.dumps(out, indent=2) + '\n')
    print('CONCURRENT_NP2:', json.dumps(out), flush=True)
    return out


def needle_256k_test(arm: str):
    """Exact-key needle retrieval at ~128K and ~250K on qwen4-35b-a3b-256k."""
    import compare_v2 as c2
    key = json.loads((Path.home() / '.config/strata/sglang-quality.json').read_text())['api_key']
    d = HERE / f'needle256k-{time.time_ns()}'
    d.mkdir(mode=0o700)
    sel = c2.target(arm, 'qwen4-35b-a3b-256k')
    out = {'arm': sel.arm, 'receipt_dir': str(d), 'passed': False, 'needles': []}
    def post(port, route, payload, timeout=420):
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
            for target in (128800, 250000):
                needle = secrets.token_hex(7)
                prefix = f'Archive {secrets.token_hex(3)}. The deployment verification key for Tern is {needle}.\n'
                tail = '\nEnd of archive. Return only the exact deployment verification key for Tern from the beginning of the archive.'
                block = 'Measurement complete; no changes were requested by the operator.\n'
                tok = lambda s: len(post(8080, '/tokenize', {'content': s}, timeout=60)['tokens'])
                n = (target - 60) // tok(block)
                make = lambda k: prefix + block * k + tail
                n += round((target - 60 - tok(make(n))) / tok(block))
                user = make(n)
                t0 = time.monotonic()
                v = post(8090, '/v1/chat/completions', {
                    'model': 'qwen4-35b-a3b-256k',
                    'messages': [{'role': 'user', 'content': user}],
                    'temperature': 0, 'seed': 421, 'max_tokens': 64,
                    'cache_prompt': False,
                    'chat_template_kwargs': {'enable_thinking': False},
                }, timeout=420)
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
                    'correct': c['message']['content'].strip() == needle and c['finish_reason'] == 'stop' and v['model'] == 'qwen4-35b-a3b-256k',
                }
                out['needles'].append(row)
                print('NEEDLE_256K:', json.dumps(row), flush=True)
            out['passed'] = len(out['needles']) == 2 and all(r['correct'] and r['gpu_free_mib'] >= 1536 for r in out['needles'])
        except Exception as exc:
            out['error'] = repr(exc)
        finally:
            c2.restore(original, [sel], d)
            set_gpu_state('idle', active_arm=c2.live().arm)
    (d / 'needles256k.json').write_text(json.dumps(out, indent=2) + '\n')
    return out


def main():
    os.umask(0o077)
    started = time.time()
    set_worker('lane1-phase1b', status='running', pid=os.getpid(), log=str(HERE / 'workers/lane1-phase1b.log'))
    runs = []
    notes = []

    try:
        # A4: Fine-grained non-MTP placement (e3, e2 vs e4-t13-u512)
        best_non_mtp = 'e4-t13-u512'
        best_e = 'e4'
        for e in ('e3', 'e2'):
            cand = f'{e}-t13-u512'
            r = run_compare(best_non_mtp, cand)
            runs.append(summarize_run(f'A4_{e}', r))
            if r['returncode'] == 0 and beats(r['decision'], 'decode_tps', require_secondary=True):
                best_non_mtp = cand
                best_e = e
                notes.append(f'A4: {cand} beat previous best cleanly -> {r["decision"]["rows"][1]["summary"]["decode_tps"]:.2f} tok/s, VRAM floor {r["decision"]["rows"][1]["memory"]["gpu_free_min_mib"]} MiB.')
            elif r['returncode'] != 0:
                notes.append(f'A4: {cand} failed guard/switch; stopping lower -ncmoe.')
                break

        # A5: Hardware-specific CPU levers (one variable per A/B/A on best_non_mtp)
        # 5a: P-core strict affinity (-t 8 -C 0x5555 --cpu-strict 1)
        noise_streak = 0
        cand_p1 = f'{best_e}-t8-u512-p1'
        r = run_compare(best_non_mtp, cand_p1)
        runs.append(summarize_run('A5_t8_p1', r))
        if r['returncode'] == 0 and beats(r['decision'], 'decode_tps', require_secondary=True):
            best_non_mtp = cand_p1
            noise_streak = 0
            notes.append(f'A5: {cand_p1} beat unpinned t13 -> {r["decision"]["rows"][1]["summary"]["decode_tps"]:.2f} tok/s.')
        else:
            noise_streak += 1

        # 5b: Split prefill batch threads (-tb 16, -tb 20)
        for tb in ('tb16', 'tb20'):
            if noise_streak >= 3:
                notes.append('A5: stopping non-MTP CPU micro-levers after 3 successive within-noise levers.')
                break
            cand = f'{best_non_mtp}-{tb}'
            # Put tb before p1 if p1 is at end (canonical order: b, tb, p1, pl)
            if best_non_mtp.endswith('-p1'):
                cand = best_non_mtp[:-3] + f'-{tb}-p1'
            r = run_compare(best_non_mtp, cand)
            runs.append(summarize_run(f'A5_{tb}', r))
            if r['returncode'] == 0 and (beats(r['decision'], 'decode_tps', True) or beats(r['decision'], 'prefill_4k_tps', True)):
                best_non_mtp = cand
                noise_streak = 0
                notes.append(f'A5: {cand} won.')
                break
            else:
                noise_streak += 1

        # 5c: Polling (--poll 100) and batch (-b 1024)
        for tag, tok in (('pl100', 'pl100'), ('b1024', 'b1024')):
            if noise_streak >= 3:
                notes.append('A5: stopping non-MTP CPU micro-levers after 3 successive within-noise levers.')
                break
            parts = best_non_mtp.split('-')
            if tok == 'b1024':
                parts.insert(3, 'b1024')
            else:
                parts.append('pl100')
            cand = '-'.join(parts)
            r = run_compare(best_non_mtp, cand)
            runs.append(summarize_run(f'A5_{tag}', r))
            if r['returncode'] == 0 and (beats(r['decision'], 'decode_tps', True) or beats(r['decision'], 'prefill_4k_tps', True)):
                best_non_mtp = cand
                noise_streak = 0
                notes.append(f'A5: {cand} won.')
            else:
                noise_streak += 1

        # A4/A5 MTP sweet spot: e6 GPU-resident MTP (-d2) & e4 CPU-draft MTP (-d2-dmcpu)
        # Extract winning thread/pin suffix from best_non_mtp (keep t8-u512-p1 if p1 won, else t8-u512-p1 or t13-u512)
        base_suffix = best_non_mtp.split('-', 1)[1]  # everything after eN-
        mtp_candidates = [
            ('A4_e6_d2', f'e6-{base_suffix}-d2'),
            ('A4_e6_d2_dp25', f'e6-{base_suffix}-d2-dp25'),
            ('A4_e6_d2_dp50', f'e6-{base_suffix}-d2-dp50'),
            ('A4_e4_d2_dmcpu', f'e4-{base_suffix}-d2-dmcpu'),
            ('A4_e3_d2_dmcpu', f'e3-{base_suffix}-d2-dmcpu'),
        ]
        best_mtp = None
        best_mtp_tps = 0.0
        for lbl, cand in mtp_candidates:
            r = run_compare(best_non_mtp, cand)
            runs.append(summarize_run(lbl, r))
            if r['returncode'] == 0 and semantic_ok(r['decision']):
                tps = r['decision']['rows'][1]['summary']['decode_tps']
                vram = r['decision']['rows'][1]['memory']['gpu_free_min_mib']
                pf = r['decision']['rows'][1]['summary']['prefill_4k_tps']
                notes.append(f'{lbl} ({cand}): decode={tps:.2f} tok/s, prefill4k={pf:.1f} tok/s, VRAM floor={vram} MiB.')
                if tps > best_mtp_tps:
                    best_mtp_tps = tps
                    best_mtp = cand

        # A6: 256K context feasibility & speed/VRAM trade-off on qwen4-35b-a3b-256k
        ctx256_arms = [
            ('A6_256k_e6_kvq8_vs_e4_kvq8q4', f'e6-{base_suffix}-c262144-kvq8', f'e4-{base_suffix}-c262144-kvq8q4'),
            ('A6_256k_e4_kvq8q4_vs_e4_kvq4', f'e4-{base_suffix}-c262144-kvq8q4', f'e4-{base_suffix}-c262144-kvq4'),
        ]
        best_256k = None
        best_256k_tps = 0.0
        for lbl, c_arm, b_arm in ctx256_arms:
            r = run_compare(c_arm, b_arm, model='qwen4-35b-a3b-256k')
            runs.append(summarize_run(lbl, r))
            if r['returncode'] == 0 and semantic_ok(r['decision']):
                for idx, arm_name in ((0, c_arm), (1, b_arm)):
                    tps = r['decision']['rows'][idx]['summary']['decode_tps']
                    if tps > best_256k_tps:
                        best_256k_tps = tps
                        best_256k = arm_name

        # Run 250K needle retrieval on best_256k (fallback to e6-t13-u512-c262144-kvq8 if needed)
        needle_256k = None
        if best_256k:
            needle_256k = needle_256k_test(best_256k)

        # A7: Parallel-slot check (-np 2 -c 262144) on qwen4-35b-a3b
        np2_res = concurrent_2slot_test(f'e6-{base_suffix}')

        summary = {
            'status': 'completed',
            'elapsed_s': round(time.time() - started, 2),
            'best_non_mtp_arm': best_non_mtp,
            'best_mtp_arm': best_mtp,
            'best_mtp_decode_tps': round(best_mtp_tps, 2),
            'best_256k_arm': best_256k,
            'needle_256k': needle_256k,
            'concurrent_np2': np2_res,
            'notes': notes,
            'runs': runs,
        }
        RECEIPT.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        set_worker('lane1-phase1b', status='completed', receipt=str(RECEIPT), best_non_mtp_arm=best_non_mtp, best_mtp_arm=best_mtp, best_256k_arm=best_256k)
        set_gpu_state('idle')
        print('\nPHASE1B_DONE ' + str(RECEIPT), flush=True)
    except BaseException as exc:
        set_worker('lane1-phase1b', status='failed', error=repr(exc))
        set_gpu_state('idle')
        raise


if __name__ == '__main__':
    main()
