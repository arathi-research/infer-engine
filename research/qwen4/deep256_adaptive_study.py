"""Offline fixed-route placement screen. No GPU, service, prompt text or speed projection."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import deep256_campaign_down as down
import deep256_campaign_guard as guard
import deep256_campaign_trace as trace
from deep256_panel import need
import deep256_profile_screen as profile
from run_deep256_decision_replay import replay_campaign

HERE = Path(__file__).resolve().parent
SOURCE = HERE/'deep256_adaptive_replay.cpp'
METRICS = {'hits', 'lookups', 'offloads', 'cpu_jobs', 'cpu_groups', 'cpu_rows', 'h2d_bytes', 'd2h_bytes',
           'dispatches', 'distinct', 'useful_arrivals', 'readmissions', 'incoming_miss_rows', 'landings',
           'forced_landings'}


def _copies(row):
    return row['h2d_bytes'] + row['d2h_bytes']


def _safe(a, b):
    return all(b[key] <= a[key] for key in ('cpu_jobs', 'cpu_rows', 'offloads'))


def decide(witness, replay):
    """Use each stratum independently; neither can subsidize the other or hide a bad cold start."""
    timeline = witness['timeline']
    stock, alternative = replay['stock'], replay['gain_2']
    need(len(witness['requests']) == len(stock) == len(alternative) == 24 and len(replay['strata']) == 2 and
         timeline['launches'] == replay['windows'] and timeline['rounds'] == replay['decode_windows'] and
         timeline['swaps']*down.BLOB_BYTES == sum(row['h2d_bytes'] for row in stock), 'incomplete timeline')
    for observed, a, b in zip(witness['requests'], stock, alternative, strict=True):
        for row in (a, b):
            need(row.keys() == METRICS and all(type(x) is int and x >= 0 for x in row.values()) and
                 row['offloads'] == 0 and row['lookups'] == observed['rows'] == row['hits'] + row['cpu_rows'] and
                 row['dispatches'] == observed['groups'] and row['distinct'] == observed['jobs'] and
                 row['cpu_groups'] <= row['cpu_jobs'] <= row['cpu_rows'] <= 6*row['cpu_jobs'] and
                 row['incoming_miss_rows'] <= row['cpu_rows'] and row['forced_landings'] <= row['landings'] and
                 max(row['useful_arrivals'], row['readmissions'])*down.BLOB_BYTES <= row['h2d_bytes'] and
                 row['h2d_bytes'] >= row['d2h_bytes'] and
                 row['h2d_bytes'] % down.BLOB_BYTES == row['d2h_bytes'] % down.BLOB_BYTES == 0,
                 'invalid replay work')
        need(all(a[key] == observed[key] for key in ('cpu_groups', 'cpu_jobs', 'cpu_rows')),
             'native exposure differs from replay')
    cold = all(_safe(a, b) and _copies(b) <= _copies(a) for a, b in zip(stock[:2], alternative[:2]))
    results = []
    for (lo, hi), summary in zip(((1, 17), (17, 23)), replay['strata'], strict=True):
        for name, data in (('stock', stock), ('gain_2', alternative)):
            need(summary[name] == {k: sum(row[k] for row in data[lo:hi]) for k in METRICS} and
                 summary['worst_'+name+'_jobs'] == max(row['cpu_jobs'] for row in data[lo:hi]),
                 'changed stratum totals or worst writer')
        a, b = summary['stock'], summary['gain_2']
        reduced = _copies(a) > 0 and 10*_copies(b) <= 9*_copies(a)
        safe = _safe(a, b) and summary['worst_gain_2_jobs'] <= summary['worst_stock_jobs']
        results.append(dict(summary, writers=hi-lo, copies_reduced=reduced, no_regression=safe))
    return dict(strata=results, cold=cold, screen=cold and all(s['copies_reduced'] and s['no_regression'] for s in results),
                timed=False, deployment=False)


def visibility(events, routes, panel, observed):
    # Reuse the independent profile recorder, not #37's initial ranking. The
    # actual pre-start physical slot assignments came from this request panel.
    with events.open('rb') as stream:
        stream.readline(8192)
        tag, *slots = stream.readline(128 << 10).split()
    need(tag == b'SLOTS' and len(slots) == profile.PAIRS, 'missing initial membership')
    order = [pair for pair, slot in enumerate(slots) if int(slot) >= 0]
    need(len(order) == profile.SLOTS, 'wrong visible residency')
    history = profile._History(order)
    with routes.open('rb') as stream:
        stream.seek(panel['route_offsets'][1])
        for i, receipt in enumerate(panel['cases'], 1):
            history.writer(stream, receipt)
            check = history.writers[-1]
            need(stream.tell() == panel['route_offsets'][i+1] and
                 observed[i] == dict(groups=check['groups'], jobs=check['dispatches'], rows=check['entries'],
                                     cpu_groups=check['active_groups'], cpu_jobs=check['missed'],
                                     cpu_rows=check['missed_rows']), 'different native writer selection')
    return dict(observed_pairs=profile.PAIRS-history.owner.count(0), both=history.both.count(1),
                within=sum(r['within'] for r in history.writers), across=sum(r['across'] for r in history.writers))


def study(run, capture, evidence, journal):
    root = Path(os.environ['INFER_DATA_DIR'])/'qwen4-trial/optimization'
    guard.private(run, root, 50)
    guard.private(capture, root, 49)
    need(evidence == '35024c8f1944c1d9b1db1765980071c5d58a10f55e9aeb932a2f18a8417d918e' and
         journal == 'd00eca1dc06d74d34d11a3841708299944797b81adba83cdfb9cee3ff2e62291', 'not public 49')
    original = replay_campaign(capture, evidence, journal)
    need(original['issue'] == 49 and original['original_outcome'] == 'completed' and
         original['kind'] == guard.TRACE, 'unreleased capture')
    witness = original['trace']
    stage = run/'replay'
    stage.mkdir(mode=0o700)
    folder = capture/'comparison'/trace.ARM
    events, routes = folder/trace.EVENTS, folder/trace.capture.DUMP
    cc = Path('/usr/bin/g++')
    exe = stage/'replay'
    env = dict(PATH='/usr/bin:/bin', HOME=str(stage), TMPDIR=str(stage), CUDA_VISIBLE_DEVICES='', LC_ALL='C')
    prefix = ['bwrap', '--die-with-parent', '--unshare-net', '--unshare-pid', '--ro-bind', '/', '/',
              '--dev', '/dev', '--tmpfs', '/sys', '--proc', '/proc']
    flags = ['-std=c++20', '-O3', '-DNDEBUG', '-fno-fast-math', '-ffp-contract=off', '-Wall', '-Wextra']
    subprocess.run([*prefix, '--bind', stage, stage, cc, *flags, SOURCE, '-o', exe], cwd=stage, env=env,
                   stdin=subprocess.DEVNULL, check=True, timeout=30)
    exe.chmod(0o500)
    inputs = {str(p): down._identity(p) for p in (cc, SOURCE, Path(__file__).resolve(), exe, events, routes)}
    need(inputs[str(events)]['sha256'] == witness['events_sha256'] and
         inputs[str(routes)]['sha256'] == witness['dump_sha256'], 'changed replay sources')
    saved = down._json((folder/'panel.json').read_bytes())
    need(guard.digest(saved) == down._json((folder/'trace.json').read_bytes())['panel_sha256'],
         'changed panel for visibility reconciliation')
    flags_seen = visibility(events, routes, saved, witness['requests'])
    raw = subprocess.check_output([*prefix, exe, events, routes], cwd=stage, env=env, stdin=subprocess.DEVNULL,
                                  timeout=45)
    need(len(raw) <= 1 << 20 and raw.count(b'\n') == 1 and raw.endswith(b'\n'), 'wrong replay payload')
    down.verify_build(dict(inputs=inputs, outputs={}))
    payload = down._json(raw)
    decision = dict(decide(witness, payload), visibility=flags_seen)
    archive = dict(inputs=inputs, flags=flags, payload=payload, decision=decision, evidence=evidence, journal=journal)
    with (stage/'result.json').open('x') as out:
        json.dump(archive, out, sort_keys=True, allow_nan=False)
        out.write('\n')
        os.fchmod(out.fileno(), 0o400)
    return dict(decision, evidence_sha256=guard.digest(archive), binary_sha256=inputs[str(exe)]['sha256'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--evidence-sha256', required=True)
    parser.add_argument('--journal-sha256', required=True)
    args = parser.parse_args()
    os.umask(0o077)
    print(json.dumps(study(args.run, args.capture, args.evidence_sha256, args.journal_sha256), sort_keys=True))
