"""Score private plain / speculative / plain CPU panel receipts for #231."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

from panel import _case


GIB = 1 << 30
FIXED = dict(target='glimmer', probe='panel', slots=2, seed=173, threads=8,
             batch_threads=16, window=32768, kv='q8_0', rounds=2, draft_max=16)


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _expect(obj, **fields):
    for key, value in fields.items():
        _require(type(obj[key]) is type(value) and obj[key] == value, 'inconsistent ' + key)


def _int(value, minimum=0):
    _require(type(value) is int and value >= minimum, 'invalid integer')
    return value


def _seconds(value):
    _require(type(value) in (int, float) and math.isfinite(value) and value > 0, 'invalid time')
    return value


def _resources(r):
    _expect(r, memory_limit_bytes=23 * GIB, max_cgroup_swap_bytes=0)
    _int(r['samples'], 2)
    _int(r['server_samples'], 2)
    _int(r['min_mem_available_bytes'], 8 * GIB)
    _int(r['min_disk_free_bytes'], 16 * GIB)
    _require(_int(r['max_cgroup_current_bytes'], 1) <= _int(r['max_cgroup_peak_bytes'], 1)
             < r['memory_limit_bytes'], 'cgroup pressure')
    _int(r['max_server_vmhwm_bytes'], _int(r['max_server_vmrss_bytes'], 1))
    for key in ('pswpin', 'pswpout', 'oom_kill'):
        _int(r['host_start'][key])
    for field, keys in [('host_delta', {'pswpin', 'pswpout', 'oom_kill'}),
                        ('worker_events', {'max', 'oom', 'oom_kill', 'swap_max', 'swap_fail', 'pswpin', 'pswpout'})]:
        events = r[field]
        _require(keys <= events.keys() and all(_int(v) == 0 for v in events.values()), 'memory event')


def _task(row, turn, lane):
    case = _case(FIXED['seed'], turn, lane)
    identity = json.dumps([turn, lane, case.prompt], separators=(',', ':'))
    _expect(row, round=turn, lane=lane, kind=case.kind,
            prompt_sha256=hashlib.sha256(identity.encode()).hexdigest())
    _require(re.fullmatch('[a-f0-9]{64}', row['answer_sha256']), 'invalid answer digest')
    _seconds(row['wall_s'])
    t = row['timings']
    _expect(t, cache_n=0)
    _int(t['prompt_n'], 1)
    count = _int(t['predicted_n'])
    for key in ('prompt_ms', 'predicted_ms', 'prompt_per_second', 'predicted_per_second'):
        v = t[key]
        _require(type(v) in (float, int) and math.isfinite(v) and v >= 0, 'invalid server timing')
    n, accepted = t['draft_n'], t['draft_n_accepted']
    if n is None:
        _require(accepted is None, 'incomplete draft telemetry')
    else:
        _require(_int(accepted) <= _int(n), 'invalid acceptance')
    _expect(t, acceptance=accepted / n if n else None)
    stop, grade = row['stop_type'], row['grade']
    _require(stop in ('word', 'eos', 'limit') and type(row['truncated']) is bool, 'invalid stop')
    if row['truncated']:
        _expect(row, grade='context_truncated')
    elif stop == 'limit':
        _expect(row, grade='length')
    else:
        _require(grade in ('solved', 'format', 'silent_miss'), 'invalid grade')
    _expect(row, solved=grade == 'solved', useful=grade == 'solved' and count >= 20)
    _require(not row['solved'] or count > 0, 'empty solve')
    return t


def _arm(receipt, candidate):
    _expect(receipt, **FIXED, timing_valid=True, functional_only=False)
    _require('failure' not in receipt, 'failed run')
    mode = receipt['mode']
    _require(mode in (('ngram', 'dflash') if candidate else ('plain',)), 'unexpected mode')
    r = receipt['resources']
    _resources(r)
    m = receipt['measurements']
    _expect(m, clients=2, rounds=2, seed=FIXED['seed'])
    rows, waves, overlaps = m['tasks'], m['wave_wall_s'], m['wave_client_overlap']
    _require(len(rows) == 4 and len(waves) == len(overlaps) == 2, 'incomplete waves')
    timings = [_task(row, *divmod(i, 2)) for i, row in enumerate(rows)]
    for i, wave in enumerate(waves):
        _seconds(wave)
        overlap = overlaps[i]
        _expect(overlap, max_concurrent_calls=2)
        both = _seconds(overlap['at_least_two_s'])
        a, b = rows[2*i]['wall_s'], rows[2*i+1]['wall_s']
        _require(both <= min(a, b) and max(a, b) <= wave and
                 math.isclose(a + b, wave + both, rel_tol=1e-10), 'inconsistent client overlap')
    wall = sum(waves)
    _require(wall <= _seconds(receipt['elapsed_s']) <= _int(receipt['timeout'], 1), 'invalid elapsed time')
    grades = [row['grade'] for row in rows]
    solves = grades.count('solved')
    tokens = sum(t['predicted_n'] for t in timings)
    reports = [t for t in timings if t['draft_n'] is not None]
    drafted = sum(t['draft_n'] for t in reports) if reports else None
    accepted = sum(t['draft_n_accepted'] for t in reports) if reports else None
    _require(bool(drafted) == candidate, 'unexpected draft activity')
    _expect(m, wall_s=wall, solves=solves, useful=sum(row['useful'] for row in rows),
            tokens_predicted=tokens, tokens_per_second=tokens / wall, draft_reports=len(reports),
            draft_n=drafted, draft_n_accepted=accepted, acceptance=accepted / drafted if drafted else None)
    return dict(mode=mode, solves=solves, grades=dict(Counter(grades)), wall_s=wall,
                solves_per_hour=3600 * solves / wall, tokens=tokens, draft_n=drafted,
                draft_n_accepted=accepted, acceptance=m['acceptance'],
                client_overlap_s=[o['at_least_two_s'] for o in overlaps],
                cgroup_peak_bytes=r['max_cgroup_peak_bytes'], server_hwm_bytes=r['max_server_vmhwm_bytes'])


def score(before, candidate, after):
    """Invalid evidence raises ValueError; valid negative screens are ordinary results."""
    try:
        _require(before != after, 'reused control receipt')
        receipts = (before, candidate, after)
        loading = before['loading']
        _require(loading in ('auto', 'mmap', 'dio') and loading == candidate['loading'] == after['loading'],
                 'invalid or unmatched loading')
        ubatch = before['ubatch']
        _require(ubatch in (128, 512) and all(_int(r['ubatch']) == ubatch for r in receipts),
                 'invalid or unmatched physical batch')
        arms = [_arm(r, i == 1) for i, r in enumerate(receipts)]
        errors = lost = 0
        for a, b, c in zip(*(r['measurements']['tasks'] for r in receipts), strict=True):
            _require(a['timings']['prompt_n'] == b['timings']['prompt_n'] == c['timings']['prompt_n'],
                     'prompt token mismatch')
            lost += int((a['solved'] or c['solved']) and not b['solved'])
            errors += int(not b['solved'] and not (a['grade'] == b['grade'] == c['grade']))
        left, rate, right = (arm['solves_per_hour'] for arm in arms)
        fast, slow = max(left, right), min(left, right)
        gain = rate / fast - 1 if fast else None
        drift = fast / slow - 1 if slow else None
        passed = bool(slow and not lost and not errors and rate / fast > 1.05 and rate / fast > fast / slow)
        result = dict(valid=True, screen_passed=passed, loading=loading, ubatch=ubatch, arms=arms, gain_vs_faster=gain,
                      control_drift=drift, lost_fixes=lost, new_errors=errors,
                      overlap_scope='client calls only; server occupancy not measured')
        json.dumps(result, allow_nan=False)
        return result
    except (KeyError, TypeError, AttributeError, ArithmeticError, IndexError):
        raise ValueError('malformed receipt') from None


def _unique(pairs):
    obj = dict(pairs)
    _require(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('receipts', nargs=3, type=Path, metavar='RECEIPT')
    try:
        result = score(*(json.loads(path.read_bytes(), object_pairs_hook=_unique)
                         for path in parser.parse_args().receipts))
    except (OSError, ValueError, RecursionError):
        print(json.dumps({'valid': False, 'error': 'invalid or unmatched bracket'}))
        return 2
    print(json.dumps(result, allow_nan=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
