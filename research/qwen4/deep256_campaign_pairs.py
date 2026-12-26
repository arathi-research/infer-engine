"""Task-paired descriptive stability analysis; never a qualification decision."""
import math

import deep256_campaign as campaign
from deep256_campaign_stability import _case
from deep256_panel import need

ORDER = ('S1', 'M1', 'N1', 'N2', 'M2', 'S2')
PAIRS = {'S': ('S1', 'S2'), 'M': ('M1', 'M2'), 'N': ('N1', 'N2')}
METRICS = ('answer', 'route', 'primary', 'code', 'verified', 'holdout', 'generated', 'draft')


def _aux(row, binding, name, finish):
    need(isinstance(row, dict) and isinstance(row.get('native'), dict), 'invalid auxiliary row')
    need(row.get('name') == name and row.get('request') == binding['request'] and
         row.get('prompt') == binding['render'] and row.get('n') == binding['n'], 'unmatched auxiliary request')
    n, out, cached, thought = (row.get(k) for k in ('n', 'out', 'cached', 'thought'))
    native = row['native']
    need(all(type(v) is int for v in (n, out, cached, thought)) and n > 0 and
         0 < out <= binding['cap'] and cached == thought == 0 and row.get('finish') == finish and
         (native.get('prompt_n'), native.get('predicted_n'), native.get('cache_n')) == (n, out, 0) and
         all(type(native.get(k)) is int for k in ('prompt_n', 'predicted_n', 'cache_n')),
         'invalid auxiliary counts or finish')
    answer = row.get('answer')
    need(isinstance(answer, str) and len(answer) == 64 and
         all(c in '0123456789abcdef' for c in answer), 'invalid auxiliary digest')
    return answer


def _positive(value):
    return type(value) in (int, float) and 0 < value < math.inf


def _set(names, flags):
    tasks = [name for name, flag in zip(names, flags, strict=True) if flag]
    return {'count': len(tasks), 'tasks': tasks}


def _contrast(first, second, names, drift, rows):
    a, b = drift[first]['answer'], drift[second]['answer']
    flags_a, flags_b = [x in a for x in names], [x in b for x in names]
    categories = {'only_first': _set(names, [x and not y for x, y in zip(flags_a, flags_b)]),
                  'only_second': _set(names, [y and not x for x, y in zip(flags_a, flags_b)]),
                  'both': _set(names, [x and y for x, y in zip(flags_a, flags_b)]),
                  'neither': _set(names, [not x and not y for x, y in zip(flags_a, flags_b)])}
    x, y = categories['only_first']['count'], categories['only_second']['count']
    total = x + y
    p = min(1.0, 2 * sum(math.comb(total, k) for k in range(min(x, y) + 1)) / 2**total) if total else None
    a1, a2 = (rows[label] for label in PAIRS[first])
    b1, b2 = (rows[label] for label in PAIRS[second])
    loss = [(u['verified'] or v['verified']) and not (w['verified'] and z['verified'])
            for u, v, w, z in zip(a1, a2, b1, b2, strict=True)]
    gain = [w['verified'] and z['verified'] and not (u['verified'] or v['verified'])
            for u, v, w, z in zip(a1, a2, b1, b2, strict=True)]
    stable_changed = [u['answer'] == v['answer'] and w['answer'] == z['answer'] and u['answer'] != w['answer']
                      for u, v, w, z in zip(a1, a2, b1, b2, strict=True)]
    reduction = len(a) - len(b)
    lower = reduction >= 2
    return dict(first=first, second=second, categories=categories, signed_difference=x-y,
                exact_two_sided_p=p, diagnostic='exact paired binomial; descriptive, not population inference',
                losses=_set(names, loss), gains=_set(names, gain), stable_output_changes=_set(names, stable_changed),
                answer_drift_reduction=reduction, lower_answer_drift_with_losses=lower and any(loss),
                screen_signal=lower and not b and not drift[second]['verified'] and not any(loss))


def compare(panels, manifest):
    """Return sanitized task-level comparisons. Inputs must be live-validated and externally graded."""
    roster = campaign.tasks()
    names = [t.name for t in roster]
    need(isinstance(panels, dict) and tuple(panels) == ORDER and isinstance(manifest, list) and
         len(manifest) == 25 and all(isinstance(b, dict) for b in manifest) and
         [b.get('name') for b in manifest] == ['warm', *names, 'tool0', 'tool1'] and
         len(set(names)) == 22, 'invalid ordered manifest or panel roster')
    need(all(type(b.get('n')) is int and b['n'] > 0 and type(b.get('cap')) is int and
             b['cap'] == (32 if i == 0 else 768 if i <= 22 else 192) and
             isinstance(b.get('request'), str) and isinstance(b.get('render'), str)
             for i, b in enumerate(manifest)) and
         len({b['request'] for b in manifest[1:23]}) == 22, 'invalid manifest bindings')
    normalized, arms, auxiliary = {}, {}, []
    for label in ORDER:
        panel = panels[label]
        need(isinstance(panel, dict) and isinstance(panel.get('cases'), list) and len(panel['cases']) == 22 and
             _positive(panel.get('wall_s')) and _positive(panel.get('tool_s')) and
             panel['tool_s'] <= panel['wall_s'], 'invalid panel')
        rows = [_case(row, binding, i, False) for i, (row, binding) in
                enumerate(zip(panel['cases'], manifest[1:23], strict=True))]
        normalized[label] = rows
        auxiliary.append((_aux(panel.get('warm'), manifest[0], 'warm', 'stop'),
                          _aux(panel.get('tool'), manifest[23], 'tool', 'tool_calls')))
        ttft = [r.get('ttft_s') for r in panel['cases']]
        verdict = [r.get('verdict_s') for r in panel['cases']]
        need(all(_positive(v) for v in ttft + verdict) and
             all(_positive(r.get('reply_s')) and r.get('queue_s') == 0 and
                 r['ttft_s'] <= r['reply_s'] <= r['verdict_s'] for r in panel['cases']) and
             sum(verdict)+panel['tool_s'] <= panel['wall_s']+1e-6, 'invalid clock observations')
        native = {}
        for key in ('prompt_ms', 'predicted_ms'):
            values = [r['native'].get(key) for r in panel['cases']]
            need(all(v is None or (type(v) in (int, float) and 0 <= v < math.inf) for v in values),
                 'invalid native timings')
            if all(v is not None for v in values):
                native[key] = sum(values)
            else:
                need(all(v is None for v in values), 'incomplete native timings')
        arms[label] = dict(verified=sum(r['verified'] for r in rows), generated=sum(r['generated'] for r in rows),
                           wall_s=panel['wall_s'], tool_s=panel['tool_s'],
                           verified_per_hour=sum(r['verified'] for r in rows)*3600/panel['wall_s'],
                           ttft_s=campaign.summary(ttft), verdict_s=campaign.summary(verdict),
                           native_totals=native)
    need(len(set(auxiliary)) == 1, 'auxiliary output mismatch')
    drift, within = {}, {}
    for mode, (a, b) in PAIRS.items():
        drift[mode] = {metric: {names[i] for i, (x, y) in enumerate(zip(normalized[a], normalized[b], strict=True))
                                if x[metric] != y[metric]} for metric in METRICS}
        within[mode] = {metric: _set(names, [name in drift[mode][metric] for name in names]) for metric in METRICS}
    return dict(order=list(ORDER), arms=arms, within=within,
                contrasts={'M_vs_N': _contrast('M', 'N', names, drift, normalized),
                           'S_vs_M': _contrast('S', 'M', names, drift, normalized)})
