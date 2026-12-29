"""Untimed separation of scan movement, phase gaps and reclamation pressure."""
from itertools import pairwise

from deep256_panel import _json, need
import deep256_reclaim_baseline as baseline
import deep256_reclaim_edges as edges
import deep256_revision_phases as phases
import deep256_select_inputs as inputs

_PASSIVE = 'eec94309df94b37b4aeeae78106e802714a54f89d07f48a783f7dd05b42de824'
_COUNTERS = ('pswpin', 'pswpout', 'pgscan_direct', 'pgsteal_direct', 'pgscan_kswapd', 'pgsteal_kswapd',
             'compact_stall', 'thp_fault_alloc')
_GAUGES = ('MemAvailable', 'MemFree', 'AnonHugePages')


def _spans(samples, order, timeline):
    total = baseline.summarize(samples)
    need(total['boot_stable'] and total['time_ordered'] and total['counter_coverage'] and
         total['gauge_coverage'], 'missing or reset counters')
    scans = {k: sum(s['vmstat_after'][k] - s['vmstat'][k] for s in samples) for k in _COUNTERS}
    tags = [('stock', 'drain'), *((label, phase) for label in order for phase in ('startup', 'graded', 'release')),
            ('stock', 'restore')]
    need(len(samples) == len(tags)+1 and len(timeline['gaps']) == len(tags), 'incomplete phase partition')
    result = []
    for (a, b), (arm, phase), gap in zip(pairwise(samples), tags, timeline['gaps'], strict=True):
        need(gap['phase'] == phase, 'different phase sequence')
        delta = {k: b['vmstat'][k] - a['vmstat_after'][k] for k in _COUNTERS}
        pressure = {k: b['psi_total_us'][k] - a['psi_total_us'][k] for k in ('some', 'full')}
        # The kernel sample follows the cgroup sweep. A swap increment between
        # those instruments cannot automatically be assigned to either gap.
        aligned = all(gap[k+'_pages'] == delta[k] for k in ('pswpin', 'pswpout'))
        result.append(dict(arm=arm, phase=phase, counters=delta, psi_us=pressure, paging_aligned=aligned,
                           end_kib={k: b['meminfo_kib'][k] for k in _GAUGES},
                           end_large_free_bytes=baseline._large_free(b)))
    for key in _COUNTERS:
        need(total['vmstat_delta'][key] == scans[key] + sum(r['counters'][key] for r in result),
             'unbalanced phase partition')
    paging = timeline['global_pages']
    need(paging['unknown_intervals'] == 0 and all(paging['observed_'+key+'_pages'] == total['vmstat_delta'][key]
         for key in ('pswpin', 'pswpout')), 'unbalanced host movement')
    complete = all(r['paging_aligned'] for r in result) and not any(scans[k] for k in ('pswpin', 'pswpout'))
    return dict(observations=len(samples), phases=result, scan_deltas=scans, vmstat_delta=total['vmstat_delta'],
                psi_delta_us=total['psi_delta_us'], min_kib={k: total['meminfo_min_kib'][k] for k in _GAUGES},
                min_large_free_bytes=total['normal_buddy_min_2mib_bytes'], screen=complete)


def _bracket(source, number):
    record, _, audits, plan, proof = inputs.reopen(source, number, workers=True)
    order = plan['spec']['order']
    raw, owners, readings = inputs.boundaries(source, number, order)
    timeline = phases.account(raw, owners, order)
    fences = [_json(row)['sample'] for row in raw.splitlines()]
    samples = [row['sample'] for row in readings]
    need([row['phase'] for row in readings] == edges.labels(order) and
         all(a['end_ns'] <= b['start_ns'] for a, b in zip(fences, samples, strict=True)) and
         all(a['end_ns'] <= b['start_ns'] for a, b in zip(samples[:-1], fences[1:], strict=True)),
         'unpaired kernel and cgroup observations')
    result = _spans(samples, order, timeline)
    swap = max(r['cg']['memory.swap.current'] for a in audits.values() for r in a['worker'])
    need(swap == 0 and record['kernel']['reconciled'] and
         all(record['paging'][k] == result['vmstat_delta'][n] for n, k in
             (('pswpin', 'swap_in_pages'), ('pswpout', 'swap_out_pages'))), 'worker or host pressure mismatch')
    return dict(result, evidence_sha256=proof, phase_sha256=timeline['evidence_sha256'], worker_swap_bytes=swap,
                arms={k: dict(resources=a['resources'], backing=a['native'].get('backing', 'stock'))
                      for k, a in audits.items()})


def study(source):
    passive_root, project_root, matched_root = source
    previous = baseline.study(passive_root/'passive.json')
    need(previous['source_sha256'] == _PASSIVE, 'different passive minute')
    passive = {k: previous[k] for k in ('vmstat_delta', 'psi_delta_us', 'normal_buddy_min_2mib_bytes',
                                        'meminfo_min_kib', 'source_sha256', 'quiet')}
    project = _bracket(project_root, 167) if project_root is not None else None
    matched = _bracket(matched_root, 168) if matched_root is not None else None
    complete = all(r is not None and r['screen'] for r in (project, matched))
    return dict(passive=passive, project=project, matched=matched, screen=complete, timing=False)
