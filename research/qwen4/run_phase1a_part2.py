#!/usr/bin/env python3
"""Finish remaining Track A Phase 1A comparisons (u128, e4-d1 VRAM check, e8-d2, e8-d3)."""
import json
import os
import sys
import time
from pathlib import Path

from coord import set_gpu_state, set_worker
from run_phase1a import behavioral_pass, run_compare

HERE = Path(__file__).resolve().parent
RECEIPT = HERE / 'workers/lane1-phase1a-part2.json'


def main():
    os.umask(0o077)
    started = time.time()
    set_worker('lane1-phase1a-part2', status='running', pid=os.getpid())
    pairs = [
        ('A2_u128', 'e4-t13-u256', 'e4-t13-u128'),
        ('A3_e4_d1', 'e4-t13-u512', 'e4-t13-u512-d1'),
        ('A3_e8_d2', 'e4-t13-u512', 'e8-t13-u512-d2'),
        ('A3_e8_d3', 'e4-t13-u512', 'e8-t13-u512-d3'),
    ]
    results = []
    for label, ctrl, cand in pairs:
        r = run_compare(ctrl, cand)
        results.append({
            'label': label,
            'control': ctrl,
            'candidate': cand,
            'returncode': r['returncode'],
            'receipt_dir': r['receipt_dir'],
            'passed_strict': r['decision']['passed'] if r['decision'] else False,
            'passed_behavioral': behavioral_pass(r['decision']),
            'metrics': r['decision']['metrics'] if r['decision'] else None,
            'cand_summary': r['decision']['rows'][1]['summary'] if r['decision'] else None,
            'cand_memory': r['decision']['rows'][1]['memory'] if r['decision'] else None,
            'tail': r['tail'],
        })
    summary = {'status': 'completed', 'elapsed_s': round(time.time() - started, 2), 'runs': results}
    RECEIPT.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    set_worker('lane1-phase1a-part2', status='completed', receipt=str(RECEIPT))
    set_gpu_state('idle')
    print('\nPHASE1A_PART2_DONE ' + str(RECEIPT), flush=True)


if __name__ == '__main__':
    main()
