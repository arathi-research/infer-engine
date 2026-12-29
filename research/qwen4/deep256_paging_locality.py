"""Read-only page attribution for the restored, unsafe public 138 bracket."""
from collections import Counter, defaultdict
from itertools import pairwise
import math
from pathlib import Path

import deep256_arena_stop as stop
import deep256_paging_fences as fences
from deep256_panel import _json, digest, need
from deep256_revision_phases import _host

_PHASE_EVIDENCE_SHA = '5eb2475ab4b39d4a4d398b02da03417a91401f77925cda133f98a2559e0e7629'
_PHASE_FILE_SHA = '3252a49abd9f0ba093a10347f2eb785d8f6b269c16043e1a4a692df4c953254b'
# These are the resource entries in the authenticated public 138 _Snapshot.
_RESOURCE_SHA = {
    'A1': 'b04674fc25d94ebe323d258ae7c41676c98e97b9e2cf1a91f7e04c4d7bfacf1c',
    'B1': '6191086b6ce6d5d8811078183e89b9ec97dff0f75b6d27b0f27a7ca0b1fb7fda',
    'B2': '74ce73264b98739974e65280c8b1943149518ec8212fa763d8c2aee8e7638f7b',
    'A2': 'c3263b03ad6650deb6fbfb1b4382c5b6fb97b5d1626bc606bb4a08974d3c565d',
}
_DIRECTIONS = ('pswpin', 'pswpout')
_DEPTHS = ('host', 'user_slice', 'user_account', 'user_manager', 'application_slice')


def _pinned_rows(raw, actual, expected):
    need(actual == expected, 'different pinned paging input')
    lines = raw.split(b'\n')
    need(len(lines) > 1 and not lines[-1], 'incomplete pinned paging input')
    rows = [_json(line) for line in lines[:-1]]
    need(all(isinstance(row, dict) for row in rows), 'invalid pinned paging row')
    return rows


def _read_pinned(snapshot, name, expected):
    raw = snapshot.read(name, 0o600)
    return _pinned_rows(raw, snapshot.files[name], expected)


def _phase_rows(snapshot, order):
    name = 'phase-fences.jsonl'
    rows = _read_pinned(snapshot, name, _PHASE_FILE_SHA)
    receipts = [f'comparison/{arm}/owner.json' for arm in order]
    for path in receipts:
        snapshot.read(path)
    need(digest([snapshot.files[path] for path in (name, *receipts)]) == _PHASE_EVIDENCE_SHA,
         'different published phase evidence')
    return rows


def _parent(group):
    return group.rpartition('/')[0] or '/'


def _inventory(edge):
    children = defaultdict(dict)
    for group, identity in edge['groups'].items():
        if group != '/':
            children[_parent(group)][group] = identity
    return children


def _locality(a, b, direction, pages, owner):
    edges = a['before'], a['after'], b['before'], b['after']
    chain = fences._parents(a['worker'])
    need(chain == fences._parents(b['worker']) and len(chain) == len(_DEPTHS), 'different paging hierarchy')
    names = dict(zip(chain, _DEPTHS, strict=True))
    children = tuple(_inventory(edge) for edge in edges)
    mandatory = tuple(dict(pairwise((*chain, worker))) for worker in (a['worker'], b['worker']))
    left, right = a['memory_stat_pages'], b['memory_stat_pages']
    top, stable, unknown, reasons = Counter(), Counter(), Counter(), Counter()

    def bucket(group):
        if group in names:
            return names[group]
        if group == '/system.slice':
            return 'system_slice'
        if _parent(group) == '/':
            return 'other_root_slices'
        if group == owner.get('group') and edges[0]['groups'][group][1] == owner.get('inode'):
            return 'private_worker'
        return names[_parent(group)] + '_other_children'

    def unidentified(group, count, reason):
        unknown[bucket(group)] += count
        reasons[reason] += count

    def delta(group):
        before, after = left[group], right[group]
        if before is not None and after is not None and after[direction] >= before[direction]:
            return after[direction] - before[direction]

    def descend(group, count):
        if group not in names:
            stable[bucket(group)] += count
            return
        cuts = tuple(level[group] for level in children)
        # The overall listed flag can be false at a released boundary. A
        # non-mandatory child proves successful enumeration of this local cut;
        # a target inserted by the sampler is not evidence of enumeration.
        if any(not cut or not edge['listed'] and not (cut.keys() - {mandatory[i // 2][group]})
               for i, (cut, edge) in enumerate(zip(cuts, edges, strict=True))):
            unidentified(group, count, 'unobserved_cut')
            return
        first = cuts[0]
        parent = edges[0]['groups'][group]
        if any(cut != first for cut in cuts[1:]):
            unidentified(group, count, 'changed_cut')
            return
        identities = [parent, *first.values()]
        if (any(identity is None or identity[0] != parent[0] for identity in identities)
                or len({tuple(identity) for identity in identities}) != len(identities)):
            unidentified(group, count, 'invalid_group_identity')
            return
        parts = {child: delta(child) for child in first}
        if None in parts.values() or sum(parts.values()) != count:
            unidentified(group, count, 'unbalanced_cut')
            return
        for child, value in parts.items():
            if value:
                if group == '/':
                    top[bucket(child)] += value
                descend(child, value)

    root = edges[0]['groups']['/']
    if any((movement := _host(x, y)) is None or movement[direction] != 0
           for x, y in (edges[:2], edges[2:])):
        unidentified('/', pages, 'boundary_scan_movement')
    elif root is None or any(edge['groups']['/'] != root for edge in edges[1:]):
        unidentified('/', pages, 'invalid_group_identity')
    elif delta('/') != pages:
        unidentified('/', pages, 'unbalanced_root')
    else:
        descend('/', pages)
    unexplained = sum(unknown.values())
    need(sum(stable.values()) + unexplained == pages, 'unaccounted locality pages')
    return dict(pages=pages, top_level_pages=dict(top), stable_subgroup_pages=dict(stable),
                unidentified_pages=unexplained, unidentified_within=dict(unknown), unidentified_causes=dict(reasons))


def _resource_intervals(rows, page_size):
    previous = baseline = None
    intervals = []
    for row in rows:
        end, paging = row.get('end_ns'), row.get('paging')
        hi = tuple(row.get(field) for field in _DIRECTIONS)
        need(fences._uint(end) and isinstance(paging, dict) and all(map(fences._uint, hi)),
             'invalid paging resource observation')
        elapsed = paging.get('elapsed_ns')
        change = tuple(paging.get('delta_' + field) for field in _DIRECTIONS)
        total = paging.get('swap_in_pages'), paging.get('swap_out_pages')
        need(fences._uint(elapsed) and 0 < elapsed < end and all(map(fences._uint, change + total)) and
             paging.get('end_ns') == end and paging.get('interval_bytes') == page_size * sum(change),
             'invalid paging resource interval')
        start = end - elapsed
        lo = fences._delta(change, hi)
        base = fences._delta(total, hi)
        need(min(base) >= 0 and (lo == base if previous is None else previous == (start, lo) and baseline == base),
             'discontinuous paging resource counters')
        intervals.append((start, end, lo, hi))
        previous, baseline = (end, hi), base
    return intervals


def _markers(rows):
    bind, ready = (next((r.get('observed') for r in rows if r['phase'] == k), None) for k in ('bind', 'ready'))
    need(all(type(n) in (float, int) and math.isfinite(n) for n in (bind, ready)) and 0 < bind < ready,
         'invalid worker observations')
    return bind, ready


def _relative(start, end, bind, ready):
    # Bound counter observations relative to the worker receipts, not page
    # events relative to allocation. Only these receipts share CLOCK_MONOTONIC;
    # phase fences are joined on absolute vmstat counts, not timestamps.
    start, end = start / 1e9, end / 1e9
    if end < bind:
        return 'before_bind'
    if start > ready:
        return 'after_ready'
    if start > bind and end < ready:
        return 'between_bind_and_ready'
    if end < ready:
        return 'bind_overlap'
    if start > bind:
        return 'ready_overlap'
    return 'bind_and_ready_overlap'


def _resource_location(intervals, markers, direction, low, high):
    counts = Counter()
    observed = 0
    matched = 0
    for start, end, lo, hi in intervals:
        # Intersect counter increments, not times or independently sampled rates.
        count = min(hi[direction], high) - max(lo[direction], low)
        if count > 0:
            counts[_relative(start, end, *markers)] += count
            observed += count
            matched += 1
    missing = high - low - observed
    need(missing >= 0, 'overlapping resource counter increments')
    return dict(matched_intervals=matched, observed_pages=observed, outside_resource_pages=missing,
                relative_pages=dict(counts))


def _account(rows, proof, order, resources, markers, owners):
    samples = [row['sample'] for row in rows]
    phases = [(None, 'drain'), *((arm, phase) for arm in order for phase in ('startup', 'graded', 'release')),
              (None, 'restore')]
    timeline = proof['phases']
    scans = [_host(sample['before'], sample['after']) for sample in samples]
    need(None not in scans, 'missing phase scan counters')
    in_scan = list(map(sum, zip(*scans, strict=True)))
    unexplained = in_scan.copy()
    totals = in_scan.copy()
    positive = []
    for (a, b), (arm, phase), historical in zip(pairwise(samples), phases, timeline['gaps'], strict=True):
        movement = _host(a['after'], b['before'])
        need(movement is not None and historical['phase'] == phase and
             movement == tuple(historical[field + '_pages'] for field in _DIRECTIONS), 'different paging gap')
        if not any(movement):
            continue
        gap = dict(phase=phase, arm=arm)
        for i, field in enumerate(_DIRECTIONS):
            if not movement[i]:
                continue
            report = _locality(a, b, i, movement[i], owners.get(arm, {}))
            report['resource'] = _resource_location(resources.get(arm, ()), markers.get(arm), i,
                                                    a['after']['vmstat_pages'][i], b['before']['vmstat_pages'][i])
            totals[i] += movement[i]
            unexplained[i] += report['unidentified_pages']
            gap[field] = report
        positive.append(gap)
    need(totals == [proof['paging'][field] for field in ('swap_in_pages', 'swap_out_pages')],
         'phase movements do not balance the host')
    return dict(positive_gaps=positive, host_pages=dict(zip(_DIRECTIONS, totals, strict=True)),
                in_scan_pages=dict(zip(_DIRECTIONS, in_scan, strict=True)),
                unidentified_pages=dict(zip(_DIRECTIONS, unexplained, strict=True)),
                screen=any(totals) and not any(unexplained))


def study(source: Path) -> dict:
    proof, _, audits = stop.read(source, workers=True)
    need(proof['outcome'] == 'unsafe' and not proof['timing'] and not proof['deployment'] and
         proof['evidence_sha256'] == stop.EVIDENCE and proof['phases']['evidence_sha256'] == _PHASE_EVIDENCE_SHA and
         tuple(audits) == tuple(_RESOURCE_SHA), 'different restored unsafe stop')
    snapshot = stop._Snapshot(source, workers=False)
    rows = _phase_rows(snapshot, audits)
    resources, markers, owners = {}, {}, {}
    for arm, expected in _RESOURCE_SHA.items():
        observed = _read_pinned(snapshot, f'comparison/{arm}/resources.jsonl', expected)
        audit = audits[arm]
        need(len(observed) == audit['resources']['samples'], 'different resource observation count')
        resources[arm] = _resource_intervals(observed, proof['paging']['page_size'])
        workers = audit['worker']
        markers[arm] = _markers(workers)
        owners[arm] = next(r['cg'] for r in workers if r['phase'] == 'bind')
    result = _account(rows, proof, tuple(audits), resources, markers, owners)
    return dict(result, outcome=proof['outcome'], evidence_sha256=proof['evidence_sha256'],
                phase_evidence_sha256=_PHASE_EVIDENCE_SHA, phase_file_sha256=_PHASE_FILE_SHA,
                timed=False, deployment=False, workers_with_zero_observed_paging=len(audits),
                controls={arm: 'resident_complement' if arm.startswith('A') else 'full_arena' for arm in audits})
