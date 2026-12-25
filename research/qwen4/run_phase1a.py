#!/usr/bin/env python3
"""Track A Phase 1A serialized GPU campaign runner (uses existing deployed picker-qwen4-tuned-default-v1)."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from coord import set_gpu_state, set_worker

HERE = Path(__file__).resolve().parent
LEDGER = HERE / 'ledger.jsonl'
RECEIPT = HERE / 'workers/lane1-phase1a.json'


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
                'summary': doc.get('summary'),
            }
            out.write(json.dumps(row) + '\n')


def wait_idle(timeout=15):
    from seal import idle
    deadline = time.monotonic() + timeout
    while True:
        try:
            idle()
            return
        except Exception:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def run_compare(control: str, candidate: str):
    wait_idle(15)
    print(f'\n=== PHASE 1A COMPARE: {control} vs {candidate} ===', flush=True)
    proc = subprocess.run(
        [sys.executable, '-B', str(HERE / 'compare.py'), control, candidate],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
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
        'control': control,
        'candidate': candidate,
        'returncode': proc.returncode,
        'receipt_dir': str(receipt_dir) if receipt_dir else None,
        'decision': decision,
        'tail': proc.stdout.splitlines()[-12:],
    }


def semantic_ok(decision):
    if not decision:
        return False
    rows = decision.get('rows', [])
    if len(rows) != 3:
        return False
    sums = [r['summary'] for r in rows]
    if not all(s.get('correct') for s in sums):
        return False
    return all(s.get('semantic_fingerprints') == sums[0].get('semantic_fingerprints') for s in sums)


def behavioral_pass(decision):
    if not semantic_ok(decision):
        return False
    primary = decision['primary']
    m = decision['metrics']
    gain = m[primary]
    return gain['worst_gain'] > max(0.01, gain['noise']) and all(v['secondary_ok'] for v in m.values())


def main():
    os.umask(0o077)
    started = time.time()
    set_worker('lane1-phase1a', status='running', pid=os.getpid(), log=str(HERE / 'workers/lane1-phase1a.log'))
    runs = []
    notes = []
    try:
        # A1: Re-verify e4-t8-u256 vs e4-t13-u256 cleanly
        r_t8 = run_compare('e4-t13-u256', 'e4-t8-u256')
        runs.append(('A1_t8', r_t8))
        best_t = 't13'
        if r_t8['returncode'] == 0 and behavioral_pass(r_t8['decision']):
            best_t = 't8'
            notes.append('A1: e4-t8-u256 beat e4-t13-u256 cleanly; adopting t8 as Phase 1A thread baseline.')
        else:
            notes.append('A1: e4-t8-u256 did not clearly beat e4-t13-u256; keeping t13.')

        base_u256 = f'e4-{best_t}-u256'

        # A2: Prefill microbatch sweep (-ub 128, -ub 512) on winning thread count
        best_u = 'u256'
        best_prefill = 0.0
        for u in ('u128', 'u512'):
            cand = f'e4-{best_t}-{u}'
            r_u = run_compare(base_u256, cand)
            runs.append((f'A2_{u}', r_u))
            if r_u['returncode'] == 0 and behavioral_pass(r_u['decision']):
                pf = r_u['decision']['rows'][1]['summary']['prefill_4k_tps']
                if pf > best_prefill:
                    best_prefill = pf
                    best_u = u
                    notes.append(f'A2: {cand} passed prefill/secondary gates ({pf:.1f} tok/s).')

        base_arm = f'e4-{best_t}-{best_u}'
        notes.append(f'Phase 1A non-MTP base arm: {base_arm}')

        # A3: Q4_K_M MTP sidecar sweep (-d1, -d2, -d3) on base_arm; fallback to e8 if VRAM floor breached
        mtp_base_e4_ok = True
        for d in ('d1', 'd2', 'd3'):
            cand = f'{base_arm}-{d}'
            r_d = run_compare(base_arm, cand)
            runs.append((f'A3_e4_{d}', r_d))
            if r_d['returncode'] != 0:
                mtp_base_e4_ok = False
                notes.append(f'A3: {cand} failed (likely VRAM floor < 1536 MiB or guard); switching MTP sweep to e8.')
                break
            dec = r_d['decision']
            if dec and not behavioral_pass(dec):
                notes.append(f'A3: {cand} ran safely (min free VRAM {dec["rows"][1]["memory"]["gpu_free_min_mib"]} MiB) but did not pass promotion threshold.')

        if not mtp_base_e4_ok:
            for d in ('d1', 'd2', 'd3'):
                cand = f'e8-{best_t}-{best_u}-{d}'
                r_d = run_compare(base_arm, cand)
                runs.append((f'A3_e8_{d}', r_d))
                if r_d['returncode'] != 0:
                    notes.append(f'A3: {cand} failed; stopping e8 MTP sweep.')
                    break

        summary = {
            'status': 'completed',
            'elapsed_s': round(time.time() - started, 2),
            'best_non_mtp_arm': base_arm,
            'mtp_e4_fit': mtp_base_e4_ok,
            'notes': notes,
            'runs': [
                {
                    'label': lbl,
                    'control': r['control'],
                    'candidate': r['candidate'],
                    'returncode': r['returncode'],
                    'receipt_dir': r['receipt_dir'],
                    'passed_strict': r['decision']['passed'] if r['decision'] else False,
                    'passed_behavioral': behavioral_pass(r['decision']),
                    'metrics': r['decision']['metrics'] if r['decision'] else None,
                    'cand_summary': r['decision']['rows'][1]['summary'] if r['decision'] else None,
                    'cand_memory': r['decision']['rows'][1]['memory'] if r['decision'] else None,
                    'tail': r['tail'],
                }
                for lbl, r in runs
            ],
        }
        RECEIPT.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
        set_worker('lane1-phase1a', status='completed', receipt=str(RECEIPT), best_non_mtp_arm=base_arm, mtp_e4_fit=mtp_base_e4_ok)
        set_gpu_state('idle')
        print('\nPHASE1A_DONE ' + str(RECEIPT), flush=True)
    except BaseException as exc:
        set_worker('lane1-phase1a', status='failed', error=repr(exc))
        set_gpu_state('idle')
        raise


if __name__ == '__main__':
    main()
