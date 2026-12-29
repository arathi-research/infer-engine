"""Capture allocator counters next to each worker boundary, never instead of paging guards."""
from itertools import pairwise

from deep256_panel import digest, need
import deep256_reclaim_baseline as baseline


def labels(order):
    return ['stock', 'drained', *(key+'-'+stage for key in order for stage in ('ready', 'graded', 'released')),
            'returned']


def check(rows, order, boot, paging):
    """Only a complete single-boot stream reconciled against the main observer is usable."""
    need([row['phase'] for row in rows] == labels(order) and
         all(a['at'] < b['at'] for a, b in pairwise(rows)), 'missing or disordered kernel observation')
    samples = [row['sample'] for row in rows]
    result = baseline.summarize(samples)
    need(result['boot_stable'] and samples[0]['boot_before'] == digest(boot) and
         result['time_ordered'] and result['counter_coverage'] and result['gauge_coverage'] and
         result['thp_modes_complete'] and all(len(m) == 1 for m in result['thp_modes'].values()),
         'incomplete kernel counter coverage')
    for key, name in (('pswpin', 'swap_in_pages'), ('pswpout', 'swap_out_pages')):
        need(samples[0]['vmstat'][key] == paging['baseline'][key] and
             samples[-1]['vmstat_after'][key] == paging['last'][key] and
             result['vmstat_delta'][key] == paging[name], 'unreconciled phase paging')
    return dict(observations=len(rows), counter_coverage=True, reconciled=True)
