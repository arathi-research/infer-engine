"""Optional phase-boundary accounting; neither a continuous monitor nor a timing gate."""
from collections import Counter
import hashlib
from itertools import pairwise
import math
from pathlib import Path
import re

import deep256_paging_fences as fences
from deep256_panel import _json, digest, need


_REVISION = ('S1', 'S2')


def _owner(raw, parent):
    owner = _json(raw)
    need(isinstance(owner, dict) and owner.keys() == {'unit', 'group', 'boot', 'inode', 'invocation'}
         and isinstance(owner['unit'], str) and owner['group'] == parent + '/' + owner['unit']
         and fences._TRIAL.fullmatch(owner['group']) and isinstance(owner['boot'], str)
         and fences._BOOT.fullmatch(owner['boot']) and fences._uint(owner['inode']) and owner['inode'] > 0
         and isinstance(owner['invocation'], str) and re.fullmatch('[0-9a-f]{32}', owner['invocation']),
         'invalid phase owner')
    return owner


def _host(a, b):
    if a['boot'] and a['boot'] == b['boot'] and a['vmstat_pages'] and b['vmstat_pages']:
        delta = fences._delta(a['vmstat_pages'], b['vmstat_pages'])
        if min(delta) >= 0:
            return delta


def _pages(deltas):
    known = [d for d in deltas if d is not None]
    return dict(intervals=len(deltas), unknown_intervals=len(deltas)-len(known),
                moving_intervals=sum(any(d) for d in known),
                observed_pswpin_pages=sum(d[0] for d in known) if known else None,
                observed_pswpout_pages=sum(d[1] for d in known) if known else None)


def _cut(a, b, host, owner=None):
    edges = a['before'], a['after'], b['before'], b['after']
    if host is None or any(_host(x, y) != (0, 0) for x, y in (edges[:2], edges[2:])):
        return 'global_or_skew'
    if owner:
        worker = owner['group']
        binding = fences._binding(edges[0], worker)
        if (not binding or any(fences._binding(e, worker) != binding for e in edges)
                or edges[0]['boot'] != owner['boot'] or edges[0]['groups'][worker][1] != owner['inode']):
            return 'worker_generation'
        if not all(e['listed'] for e in edges):
            return 'incomplete_branch'
        groups = [e['groups'] for e in edges]
    else:
        groups = [{n: v for n, v in e['groups'].items() if n.count('/') == 1} for e in edges]
        # An absent stock leaf clears listed for the entire tree. A non-path sibling can only
        # have come from a successful root enumeration, unlike the mandatory /user.slice entry.
        if any(not e['listed'] and len(g) <= 2 for e, g in zip(edges, groups)):
            return 'incomplete_root'
    first = groups[0]
    if any(g != first for g in groups):
        return 'churn'
    if (None in first.values() or len({tuple(v) for v in first.values()}) != len(first)
            or any(v[0] != first['/'][0] for v in first.values())):
        return 'group_identity'
    left, right = a['memory_stat_pages'], b['memory_stat_pages']
    if any(left[n] is None or right[n] is None for n in first):
        return 'missing_counter'
    changes = {n: fences._delta(left[n], right[n]) for n in first}
    if any(min(d) < 0 for d in changes.values()):
        return 'counter_reset'
    if owner:
        if fences._partition(worker, changes, host) is None:
            return 'unreconciled'
        return changes[worker]
    root = changes.pop('/')
    if root != host or tuple(map(sum, zip(*changes.values()))) != root:
        return 'unreconciled'
    # Only a balanced cut makes the remainder the sum of the other top-level siblings.
    user = changes['/user.slice']
    system = changes.get('/system.slice', (0, 0))
    return dict(user=list(user), system=list(system),
                other=[root[i] - user[i] - system[i] for i in (0, 1)])


def _summary(results):
    causes = Counter(r for r in results if isinstance(r, str))
    return dict(_pages([None if isinstance(r, str) else r for r in results]), unknown_causes=dict(causes))


def analyze(source: Path) -> dict:
    """Account for nine scans and eight disjoint gaps. Observed counts cover known spans only."""
    try:
        raw = (source/'phase-fences.jsonl').read_bytes()
        receipts = [(source/'comparison'/arm/'owner.json').read_bytes() for arm in _REVISION]
    except OSError:
        return dict(available=False)
    return account(raw, receipts, _REVISION)


def account(raw, receipts, order):
    """Attribute only disjoint, owner-bound gaps in the supplied worker order."""
    need(len(order) == len(receipts) == len(set(order)) > 0, 'ambiguous phase order')
    stages = ('ready', 'graded', 'released')
    phases = ('stock', 'drained', *(arm+'-'+stage for arm in order for stage in stages), 'returned')
    names = ('drain', *('startup', 'graded', 'release') * len(order), 'restore')
    ready = range(2, len(phases)-1, 3)
    lines = raw.split(b'\n')
    need(len(lines) == len(phases)+1 and not lines[-1], 'incomplete phase journal')
    samples = []
    previous = 0
    for phase, line in zip(phases, lines):
        row = _json(line)
        need(isinstance(row, dict) and row.keys() == {'at', 'phase', 'sample'} and row['phase'] == phase
             and type(row['at']) in (int, float) and previous < row['at'] < math.inf, 'wrong phase sequence')
        previous = row['at']
        samples.append(row['sample'])
    stock = samples[0].get('worker') if isinstance(samples[0], dict) else None
    need(isinstance(stock, str) and fences._STOCK.fullmatch(stock), 'invalid stock worker target')
    owners = {i: _owner(r, stock.rpartition('/')[0]) for i, r in zip(ready, receipts, strict=True)}
    need(all(len({o[k] for o in owners.values()}) == len(order) for k in ('unit', 'invocation')), 'reused phase owner')
    for i, sample in enumerate(samples):
        owner = owners.get(i) or owners.get(i-1)
        target = owner['group'] if owner else stock
        fences._validate(sample, trial_group=target if owner else None)
        need(sample['worker'] == target and sample['start_ns'] < sample['end_ns'], 'invalid phase sample')
        need(not i or samples[i-1]['end_ns'] < sample['start_ns'], 'overlapping phase scans')
        if owner:
            need(stock not in sample['before']['groups'] and stock not in sample['after']['groups'],
                 'unexpected stock group during trial')
        elif 0 < i < len(phases)-1:
            need(all(e['groups'][stock] is None and e['members'] is None and not e['listed']
                     for e in (sample['before'], sample['after'])) and sample['memory_stat_pages'][stock] is None,
                 'unexpected stock observation during drain')
    stock_observed = 0
    for sample in (samples[0], samples[-1]):
        binding = fences._binding(sample['before'], stock)
        stock_observed += binding is not None and binding == fences._binding(sample['after'], stock)
    scans = [_host(s['before'], s['after']) for s in samples]
    gaps = [_host(a['after'], b['before']) for a, b in pairwise(samples)]
    top = [_cut(a, b, d) for (a, b), d in zip(pairwise(samples), gaps)]
    top_deltas = [d if isinstance(cut, dict) else cut for d, cut in zip(gaps, top)]
    workers = [_cut(samples[i], samples[i+1], gaps[i], owners[i]) for i in ready]
    rest = [None if isinstance(w, str) else fences._delta(w, gaps[i]) for i, w in zip(ready, workers)]
    return dict(available=True, evidence_sha256=digest([hashlib.sha256(b).hexdigest() for b in (raw, *receipts)]),
                stock_boundaries_observed=stock_observed, global_pages=_pages(scans + gaps),
                in_scan=_pages(scans), between_scans=_pages(gaps),
                gaps=[dict(phase=phase, pswpin_pages=d[0] if d else None, pswpout_pages=d[1] if d else None,
                           top_level_pages=cut if isinstance(cut, dict) else None)
                      for phase, d, cut in zip(names, gaps, top, strict=True)],
                top_level=_summary(top_deltas), live_worker=_summary(workers), live_rest=_pages(rest))
