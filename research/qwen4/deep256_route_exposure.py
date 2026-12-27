"""Reconcile per-writer native placement with offline route-policy replay.

Replay assignments are hypothetical; they are not observed transfers or timings.
"""
from deep256_panel import need
from deep256_campaign_exposure import audit as draft_audit
from deep256_campaign_placement import observe


_POLICIES = ('cpu_only', 'fraction', 'fraction_min1')
_FIELDS = ('cpu', 'resident', 'pcie', 'skipped')


def _mapping(value, keys):
    need(type(value) is dict and set(value) == set(keys), 'invalid replay report')
    return value


def _count(value):
    need(type(value) is int and value >= 0, 'invalid replay count')
    return value


def _histogram(value, low, high):
    need(type(value) is dict, 'invalid replay histogram')
    result = {}
    for key, count in value.items():
        need(type(key) is str and len(key) <= 3 and key.isascii() and key.isdecimal() and
             key == str(int(key)) and low <= int(key) <= high, 'invalid replay histogram')
        result[key] = _count(count)
        need(count > 0, 'invalid replay histogram')
    return result


def _validate(report, row, counters):
    _mapping(report, ('windows', 'layer_windows', 'layers', 'widths', 'miss_histogram',
                      'fraction_num', 'policies', 'exposure_deltas'))
    windows = _count(report['windows'])
    layer_windows = _count(report['layer_windows'])
    need(report['layers'] == 40 and type(report['layers']) is int and
         report['fraction_num'] == 38 and type(report['fraction_num']) is int and
         windows > 0, 'invalid replay geometry')
    widths = _histogram(report['widths'], 1, 12)
    hist = _histogram(report['miss_histogram'], 0, 48)
    need(layer_windows == 40 * (windows + widths.get('12', 0)) and
         sum(widths.values()) == windows and sum(hist.values()) == layer_windows and
         all(int(key) <= 8 * min(6, max(map(int, widths))) for key in hist),
         'invalid replay geometry')
    native = row['native']
    offered, accepted = native.get('draft_n', 0), native.get('draft_n_accepted', 0)
    out = row['out']
    verified = sum(int(k) * v for k, v in widths.items())
    need(windows == out - accepted and verified == out + offered - accepted,
         'writer verification mismatch')
    policies = _mapping(report['policies'], _POLICIES)
    deltas = _mapping(report['exposure_deltas'], ('fraction_vs_cpu_only', 'fraction_min1_vs_fraction'))
    for name in _POLICIES:
        policy = _mapping(policies[name], ('distinct', 'entries'))
        for kind in ('distinct', 'entries'):
            allocation = _mapping(policy[kind], _FIELDS)
            for field in _FIELDS:
                _count(allocation[field])
            need(allocation['skipped'] == 0, 'tail-skipped routes are unsupported')
    for name in deltas:
        for value in _mapping(deltas[name], ('distinct', 'entries')).values():
            _count(value)
    base, fixed, minimum = (policies[k] for k in _POLICIES)
    chosen = sum((int(k) * 38 >> 8) * v for k, v in hist.items())
    extra = sum(v for k, v in hist.items() if 2 <= int(k) <= 6)
    need(base['distinct']['cpu'] == sum(int(k) * v for k, v in hist.items()) and
         base['distinct']['pcie'] == 0 and base['entries']['pcie'] == 0 and
         fixed['distinct']['pcie'] == chosen and minimum['distinct']['pcie'] == chosen + extra,
         'inconsistent replay assignments')
    for kind in ('distinct', 'entries'):
        b, f, m = (p[kind] for p in (base, fixed, minimum))
        need(b['resident'] == f['resident'] == m['resident'] and
             b['cpu'] == f['cpu'] + f['pcie'] == m['cpu'] + m['pcie'] and
             f['pcie'] <= m['pcie'] and
             deltas['fraction_vs_cpu_only'][kind] == f['pcie'] and
             deltas['fraction_min1_vs_fraction'][kind] == m['pcie'] - f['pcie'],
             'inconsistent replay assignments')
        if kind == 'entries':
            need(f['pcie'] >= fixed['distinct']['pcie'] and
                 m['pcie'] - f['pcie'] >= extra and
                 f['pcie'] <= 6 * chosen and m['pcie'] - f['pcie'] <= 6 * extra,
                 'inconsistent replay assignments')
    d, e = base['distinct'], base['entries']
    need(8 * layer_windows <= d['cpu'] + d['resident'] <= 320 * verified and
         d['cpu'] <= e['cpu'] <= 6 * d['cpu'] and d['resident'] <= e['resident'] <= 6 * d['resident'] and
         e['cpu'] == counters['misses'] and e['resident'] == counters['hits'] and
         e['cpu'] + e['resident'] == verified * 320,
         'writer placement mismatch')


def analyze(log, rows, reports):
    """Return sanitized aggregates; the 22 reports must be ordered writer replays."""
    draft = draft_audit('S', log, rows)
    counters = []
    placement = observe(log, rows, gpu_misses=True, routes_per_row=320, writer_counters=counters)
    need(type(reports) is list and len(reports) == 22 and len(counters) == 22,
         'incomplete replay reports')
    for row, report, counter in zip(rows[1:23], reports, counters, strict=True):
        _validate(report, row, counter)
    merged = dict(windows=0, layer_windows=0, layers=40, widths={}, miss_histogram={}, fraction_num=38,
                  policies={p: {k: {f: 0 for f in _FIELDS} for k in ('distinct', 'entries')} for p in _POLICIES},
                  exposure_deltas={d: {'distinct': 0, 'entries': 0} for d in
                                   ('fraction_vs_cpu_only', 'fraction_min1_vs_fraction')})
    affected = 0
    for report in reports:
        for key in ('windows', 'layer_windows'):
            merged[key] += report[key]
        for key in ('widths', 'miss_histogram'):
            for label, count in report[key].items():
                merged[key][label] = merged[key].get(label, 0) + count
        for policy in _POLICIES:
            for kind in ('distinct', 'entries'):
                for field in _FIELDS:
                    merged['policies'][policy][kind][field] += report['policies'][policy][kind][field]
        for delta in merged['exposure_deltas']:
            for kind in ('distinct', 'entries'):
                merged['exposure_deltas'][delta][kind] += report['exposure_deltas'][delta][kind]
        affected += report['exposure_deltas']['fraction_min1_vs_fraction']['entries'] > 0
    hist = merged['miss_histogram']
    bins = {'0': 0, '1': 0, '2-6': 0, '7+': 0}
    for key, count in hist.items():
        n = int(key)
        bins['0' if n == 0 else '1' if n == 1 else '2-6' if n <= 6 else '7+'] += count
    nonresident = placement['misses']
    extra = merged['exposure_deltas']['fraction_min1_vs_fraction']['entries']
    ratio = extra / nonresident if nonresident else 0.0
    return dict(draft=draft, placement=placement, replay=merged, miss_bins=bins,
                affected_writers=affected, extra_entries_fraction=ratio,
                screen=nonresident > 0 and extra * 20 >= nonresident and affected >= 6)
