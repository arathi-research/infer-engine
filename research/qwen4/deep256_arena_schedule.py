"""Fixed-route full RAM arena study of the native blocking adaptive tier.

Keep the capture's initial GPU map, pin mask, route order, and deterministic
window lag. Backing is full from the beginning, not added to a frozen swap
ledger. This does not predict an arena worker's startup placement, routes,
page residency, or the native timing-based switch to its async selector.
"""
import os
from pathlib import Path
import subprocess

import deep256_adaptive_study as adaptive
import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_campaign_trace as trace
from deep256_panel import need
from run_deep256_decision_replay import replay_campaign

EVIDENCE = '35024c8f1944c1d9b1db1765980071c5d58a10f55e9aeb932a2f18a8417d918e'
JOURNAL = 'd00eca1dc06d74d34d11a3841708299944797b81adba83cdfb9cee3ff2e62291'
HERE = Path(__file__).resolve().parent
BLOB = down.BLOB_BYTES
PAIRS, SLOTS = 40 * 256, 9400
_MAPS = ('windows', 'changed_windows', 'changed_pair_observations', 'changed_slot_observations',
         'changed_end_pairs', 'changed_end_slots', 'stock_rounds', 'arena_rounds', 'stock_trimmed',
         'different_choices', 'different_admissions')
_TOTALS = ('cpu_jobs', 'cpu_rows', 'offloads', 'h2d_bytes', 'd2h_bytes')
_HEADER = ('version', 'launches', 'decode_windows', 'stock_staged', 'stock_applied', 'stock_pending',
           'arena_pending', 'exchange_capacity', 'stock_backed_pairs')


def _uints(row, keys):
    return (isinstance(row, dict) and row.keys() == set(keys) and
            all(type(value) is int and value >= 0 for value in row.values()))


def _measure_group(rows):
    maps = {key: sum(r['maps'][key] for r in rows) for key in _MAPS
            if key not in ('changed_end_pairs', 'changed_end_slots')}
    for key in ('changed_end_pairs', 'changed_end_slots'):
        maps[key] = rows[-1]['maps'][key]
    maps['changed_request_ends'] = sum(r['maps']['changed_end_pairs'] > 0 for r in rows)
    a, b = [{key: sum(r[arm][key] for r in rows) for key in _TOTALS} for arm in ('stock', 'arena')]
    for work in a, b:
        work['transfer_bytes'] = work['h2d_bytes'] + work['d2h_bytes']
    return dict(stock=a, arena=b, delta={key: b[key]-a[key] for key in a}, maps=maps,
                identical_placement=not (maps['changed_windows'] or maps['changed_request_ends']),
                no_more_work=all(b[key] <= a[key] for key in ('cpu_jobs', 'cpu_rows', 'offloads', 'h2d_bytes')),
                transfer_reduced=a['transfer_bytes'] > 0 and 10*b['transfer_bytes'] <= 9*a['transfer_bytes'])


def decide(witness, payload):
    """Reconcile all 24 native requests before scoring the two writer strata."""
    need(isinstance(payload, dict) and payload.keys() == {*_HEADER, 'requests'} and
         _uints({key: payload[key] for key in _HEADER}, _HEADER) and payload['version'] == 1 and
         payload['exchange_capacity'] <= PAIRS and payload['stock_backed_pairs'] <= PAIRS,
         'invalid arena replay header')
    rows = payload['requests']
    need(isinstance(rows, list) and len(rows) == len(witness['requests']) == 24, 'incomplete arena requests')
    for r, observed in zip(rows, witness['requests'], strict=True):
        need(isinstance(r, dict) and r.keys() == {'stock', 'arena', 'maps'} and _uints(r['maps'], _MAPS),
             'invalid arena request')
        for name in ('stock', 'arena'):
            work = r[name]
            need(_uints(work, adaptive.METRICS) and work['offloads'] == 0 and
                 work['hits'] + work['cpu_rows'] == work['lookups'] == observed['rows'] and
                 work['dispatches'] == observed['groups'] and work['distinct'] == observed['jobs'] and
                 work['cpu_groups'] <= work['cpu_jobs'] <= work['cpu_rows'] <= 6*work['cpu_jobs'] and
                 work['cpu_groups'] <= work['dispatches'] and work['cpu_jobs'] <= work['distinct'] and
                 work['incoming_miss_rows'] <= work['cpu_rows'] and work['forced_landings'] <= work['landings'] and
                 max(work['useful_arrivals'], work['readmissions'])*BLOB <= work['h2d_bytes'] and
                 work['d2h_bytes'] <= work['h2d_bytes'] and
                 work['h2d_bytes'] % BLOB == work['d2h_bytes'] % BLOB == 0,
                 'inconsistent fixed-route arena work')
        a, b, m = r['stock'], r['arena'], r['maps']
        need(all(a[k] == observed[k] for k in ('cpu_groups', 'cpu_jobs', 'cpu_rows')),
             'stock selection differs from native decode work')
        need(b['d2h_bytes'] == 0 and m['changed_windows'] <= m['windows'] and
             m['changed_windows'] <= m['changed_pair_observations'] <= m['changed_windows']*PAIRS and
             m['changed_windows'] <= m['changed_slot_observations'] <= m['changed_windows']*SLOTS and
             m['changed_end_pairs'] <= PAIRS and m['changed_end_slots'] <= SLOTS and
             bool(m['changed_end_pairs']) == bool(m['changed_end_slots']) and
             max(m['different_choices'], m['different_admissions']) <= m['stock_rounds']+m['arena_rounds'] and
             a['h2d_bytes']//BLOB + m['stock_trimmed'] <= 96*m['stock_rounds'] and
             b['h2d_bytes']//BLOB <= 96*m['arena_rounds'], 'invalid arena map or transfer reconciliation')
        need(m['changed_windows'] or all(a[k] == b[k] for k in ('cpu_groups', 'cpu_jobs', 'cpu_rows')),
             'unchanged verifier maps changed CPU work')
    timeline = witness['timeline']
    need(sum(r['maps']['windows'] for r in rows) + 7 == payload['launches'] == timeline['launches'] and
         payload['decode_windows'] == timeline['rounds'] and
         sum(r['maps']['stock_rounds'] for r in rows) == timeline['snapshots'] and
         sum(r['stock']['h2d_bytes']//BLOB for r in rows) == payload['stock_staged'] == timeline['swaps'] and
         payload['stock_applied'] == timeline['applied'] and
         payload['stock_staged'] == payload['stock_applied'] + payload['stock_pending'] and
         payload['stock_pending'] <= 96 and
         payload['arena_pending'] <= min(96, rows[-1]['arena']['h2d_bytes']//BLOB), 'unmatched arena timeline')
    strata = [dict(_measure_group(rows[lo:hi]), writers=hi-lo) for lo, hi in ((1, 17), (17, 23))]
    warm, terminal = _measure_group(rows[:1]), _measure_group(rows[-1:])
    return dict(strata=strata, warm=warm, terminal_tool=terminal,
                screen=(warm['identical_placement'] and terminal['identical_placement'] and
                        all(s['identical_placement'] and s['no_more_work'] and s['transfer_reduced'] for s in strata)),
                schedule=dict(schedule='blocking_full_arena_fixed_routes', gain=1.5, lag_windows=2,
                              arena_bytes=PAIRS*BLOB, stock_initial_backed_pairs=payload['stock_backed_pairs'],
                              stock_exchange_capacity=payload['exchange_capacity'],
                              stock_pending=payload['stock_pending'], arena_pending=payload['arena_pending']),
                native_default=dict(identified=False,
                                    reason='Arena auto-async depends on unobserved arena timing; its selector '
                                           'and tick schedule need not preserve blocking victim order or lag.'),
                startup_transfer_included=False, timed=False, deployment=False)


def study(source: Path, *, run: Path) -> dict:
    """Build and run the checked selector on the authenticated public 49 trace."""
    root = Path(os.environ['INFER_DATA_DIR'])/'qwen4-trial/optimization'
    guard.private(run, root, 136)
    guard.private(source, root, 49)
    original = replay_campaign(source, EVIDENCE, JOURNAL)
    need(original['issue'] == 49 and original['kind'] == guard.TRACE and original['original_outcome'] == 'completed',
         'not the released public 49 trace')
    witness = original[trace.ARM]
    folder = source/'comparison'/trace.ARM
    events, routes = folder/trace.EVENTS, folder/trace.capture.DUMP
    stage = run/'replay'
    stage.mkdir(mode=0o700)
    executable = stage/'arena-schedule'
    compiler = Path('/usr/bin/g++')
    code = HERE/'deep256_arena_schedule.cpp'
    inputs = {str(path): down._identity(path) for path in (events, routes, code, adaptive.SOURCE, compiler)}
    need(inputs[str(events)]['sha256'] == witness['events_sha256'] and
         inputs[str(routes)]['sha256'] == witness['dump_sha256'], 'changed arena replay inputs')
    prefix = ['bwrap', '--die-with-parent', '--unshare-net', '--unshare-pid', '--ro-bind', '/', '/',
              '--dev', '/dev', '--tmpfs', '/sys', '--proc', '/proc']
    env = dict(PATH='/usr/bin:/bin', HOME=str(stage), TMPDIR=str(stage), CUDA_VISIBLE_DEVICES='', LC_ALL='C')
    # Preserve native tie ordering, binary32 gain rounding and lag.
    flags = ['-std=c++20', '-O3', '-DNDEBUG', '-fno-fast-math', '-ffp-contract=off', '-Wall', '-Wextra']
    subprocess.run([*prefix, '--bind', stage, stage, compiler, *flags, code, '-o', executable],
                   cwd=stage, env=env, stdin=subprocess.DEVNULL, check=True, timeout=30)
    executable.chmod(0o500)
    guard.owned(executable, mode=0o500)
    inputs[str(executable)] = down._identity(executable)
    raw = subprocess.check_output([*prefix, executable, events, routes], cwd=stage,
                                  env=env, stdin=subprocess.DEVNULL, timeout=45)
    need(len(raw) <= 1 << 20 and raw.count(b'\n') == 1 and raw.endswith(b'\n'), 'wrong arena replay payload')
    down.verify_build(dict(inputs=inputs, outputs={}))
    return dict(decide(witness, down._json(raw)), plan_sha256=original['plan_sha256'], evidence_sha256=EVIDENCE,
                journal_sha256=JOURNAL, events_sha256=witness['events_sha256'], routes_sha256=witness['dump_sha256'],
                binary_sha256=inputs[str(executable)]['sha256'])
