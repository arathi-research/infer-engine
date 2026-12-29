"""Strict #95 verifier-step wire reduction and paired scoring."""
import random
import re
from statistics import median

from deep256_panel import need

ORDER = ('A1', 'B1', 'B2', 'A2', 'A3', 'B3')
PROBES = ORDER[-2:]
_UINT = r'([0-9]{1,20})'
_BEGIN = re.compile(r'deep256 fixed: begin ' + ' '.join([_UINT]*3), re.ASCII)
_STEP = re.compile(r'deep256 step: ' + ' '.join([_UINT]*2) + r' ([AB]) ' + ' '.join([_UINT]*4), re.ASCII)
_SPAN = re.compile(r'deep256 span: ' + ' '.join([_UINT]*5), re.ASCII)
_COMMIT = re.compile(r'deep256 fixed: commit ' + ' '.join([_UINT]*2), re.ASCII)
_MAX_NS = 30_000_000_000
_MAX_U64 = (1 << 64) - 1


def _union(intervals):
    ordered = sorted(intervals)
    if not ordered:
        return 0
    start, end = ordered[0]
    total = 0
    for left, right in ordered[1:]:
        if left > end:
            total += end - start
            start, end = left, right
        else:
            end = max(end, right)
    return total + end - start


def _summary(spans, host):
    intervals = [(a, b) for _, a, b in spans]
    union = _union(intervals)
    summed = sum(b-a for a, b in intervals)
    widths = {}
    for width in (512, 8192):
        group = [(a, b) for n, a, b in spans if n == width]
        widths[str(width)] = {'count': len(group), 'sum_ns': sum(b-a for a, b in group),
                              'union_ns': _union(group)}
    return {'host_ns': host, 'union_ns': union, 'sum_ns': summed,
            'overlap_ns': summed-union, 'coverage': union/host, 'widths': widths}


def parse(text, shape, label):
    need(label in ORDER and isinstance(text, str), 'invalid step input')
    need(isinstance(shape, list) and len(shape) == 15, 'invalid step shape')
    for i, row in enumerate(shape):
        need(isinstance(row, dict) and all(key in row for key in ('i', 'p', 't', 'k', 'input_sha256')),
             'invalid shape row')
        need(type(row['i']) is int and row['i'] == i and type(row['p']) is int and row['p'] >= 0
             and type(row['k']) is int and row['k'] >= 0 and type(row['t']) is int
             and row['t'] == (1 if i == 0 else 6)
             and isinstance(row['input_sha256'], str)
             and re.fullmatch(r'[0-9a-f]{64}', row['input_sha256']) is not None, 'invalid shape values')
    probe = int(label in PROBES)
    state, index, ns, spans, windows = 'begin', 0, [], [], []
    previous_end = 0
    for line in text.splitlines():
        # The caller validates the prefill marker and its phase independently.
        if 'deep256 ' not in line or line.startswith('deep256 prefill: '):
            continue
        need(line.isascii(), 'non-ASCII marker')
        if state == 'begin':
            m = _BEGIN.fullmatch(line)
            need(m is not None and index < 15, 'unexpected begin marker')
            values = tuple(map(int, m.groups()))
            row = shape[index]
            need(values == (index, row['p'], row['t']), 'wrong begin marker')
            state = 'step'
        elif state == 'step':
            m = _STEP.fullmatch(line)
            need(m is not None, 'unexpected step marker')
            i, t, role, elapsed, small, large, actual_probe = m.groups()
            i, t, elapsed, small, large, actual_probe = map(int, (i, t, elapsed, small, large, actual_probe))
            need(i == index and t == shape[index]['t'] and role == label[0]
                 and 0 < elapsed <= _MAX_NS and actual_probe == probe
                 and (small, large) == ((0, 0) if t == 1 else (100, 10)), 'invalid step attribution')
            ns.append(elapsed)
            spans = []
            state = 'span' if probe and t == 6 else 'commit'
        elif state == 'span':
            m = _SPAN.fullmatch(line)
            need(m is not None, 'missing or malformed span')
            i, j, width, start, end = map(int, m.groups())
            need(i == index and j == len(spans) and width in (512, 8192)
                 and 0 < start < end <= _MAX_U64, 'invalid span')
            spans.append((width, start, end))
            if len(spans) == 110:
                need(sum(n == 512 for n, _, _ in spans) == 100, 'wrong span widths')
                low = min(a for _, a, _ in spans)
                high = max(b for _, _, b in spans)
                # Device and host clocks have different epochs. Compare only durations.
                need(low >= previous_end and (high-low)*100 <= ns[-1]*105 + 10_000_000,
                     'stale or implausible device timestamps')
                previous_end = high
                windows.append(_summary(spans, ns[-1]))
                state = 'commit'
        else:
            m = _COMMIT.fullmatch(line)
            need(m is not None and tuple(map(int, m.groups())) == (index, shape[index]['k']),
                 'unexpected commit marker')
            index += 1
            state = 'begin'
    need(index == 15 and state == 'begin', 'incomplete step wire')
    result = {'ns': ns, 'projections': 14}
    if probe:
        widths = {str(w): {'count': sum(x['widths'][str(w)]['count'] for x in windows),
                           'sum_ns': sum(x['widths'][str(w)]['sum_ns'] for x in windows),
                           'union_ns': sum(x['widths'][str(w)]['union_ns'] for x in windows)}
                  for w in (512, 8192)}
        host = sum(x['host_ns'] for x in windows)
        union = sum(x['union_ns'] for x in windows)
        result['spans'] = {'windows': windows, 'host_ns': host, 'union_ns': union,
                           'sum_ns': sum(x['sum_ns'] for x in windows),
                           'overlap_ns': sum(x['overlap_ns'] for x in windows),
                           'coverage': union/host, 'widths': widths}
    return result


def score(arms):
    need(isinstance(arms, dict) and set(arms) == set(ORDER), 'invalid scoring arms')
    aggregates = {}
    for label in ORDER:
        arm = arms[label]
        need(isinstance(arm, dict) and arm.keys() == ({'ns', 'projections', 'spans'} if label in PROBES
                                                      else {'ns', 'projections'}), 'invalid parsed arm')
        values = arm['ns']
        need(isinstance(values, list) and len(values) == 15
             and all(type(x) is int and 0 < x <= _MAX_NS for x in values)
             and type(arm['projections']) is int and arm['projections'] == 14, 'invalid arm values')
        aggregates[label] = {'t1_ns': values[0], 'first_t6_ns': values[1],
                             'primary_total_ns': sum(values[2:]), 'primary_median_ns': median(values[2:]),
                             'all_t6_total_ns': sum(values[1:])}
        if label in PROBES:
            need(isinstance(arm['spans'], dict) and arm['spans'].get('host_ns') == sum(values[1:]),
                 'missing spans or changed instrumented intervals')
    a1, a2 = (arms[x]['ns'][2:] for x in ('A1', 'A2'))
    best = min(sum(a1), sum(a2))
    drift = abs(sum(a1)-sum(a2))
    best_median = min(aggregates[x]['primary_median_ns'] for x in ('A1', 'A2'))
    best_all = min(aggregates[x]['all_t6_total_ns'] for x in ('A1', 'A2'))
    # Draw once per replicate so all four arms share each paired index vector.
    rng = random.Random(173)
    ratios = {'B1': [], 'B2': []}
    candidates_ns = {label: arms[label]['ns'][2:] for label in ratios}
    for _ in range(10000):
        indices = [rng.randrange(13) for _ in range(13)]
        control = min(sum(a1[i] for i in indices), sum(a2[i] for i in indices))
        for label in ratios:
            values = candidates_ns[label]
            ratios[label].append(control/sum(values[i] for i in indices))
    candidates = {}
    for label in ('B1', 'B2'):
        data = aggregates[label]
        ordered = sorted(ratios[label])
        total = data['primary_total_ns']
        gates = {'five_percent': total*100 <= best*95, 'above_drift': best-total > drift,
                 'paired_lower_above_one': ordered[249] > 1,
                 'median_secondary': data['primary_median_ns']*100 <= best_median*103,
                 'all_t6_secondary': data['all_t6_total_ns']*100 <= best_all*103}
        candidates[label] = {'faster_stock_over_candidate': best/total,
                             'paired_ci95': [ordered[249], ordered[9749]], 'gates': gates,
                             'pass': all(gates.values())}
    return {'lead': all(candidates[x]['pass'] for x in candidates), 'arms': aggregates,
            'faster_stock_total_ns': best, 'stock_gap_ns': drift, 'candidates': candidates}
