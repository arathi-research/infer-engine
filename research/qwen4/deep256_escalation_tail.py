"""Tail costs and paired outcomes for observed hard-panel escalation paths."""
import math

from deep256_hard_score import calls
from deep256_panel import need

_STARTS = ('S1', 'S2')
_DOMAINS = ('dispatch', 'settlement')
_POLICIES = ('eager', 'fresh', 'insured')


def _distribution(values):
    ordered = sorted(values)
    need(bool(ordered), 'empty task population')
    return {'min': ordered[0], 'p90': ordered[(9 * len(ordered) + 9) // 10 - 1],
            'max': ordered[-1]}


def _view(tasks, policy, timed):
    samples = {'calls': [], 'extra_calls': [], 'retries': [], 'inputs': [], 'outputs': []}
    if timed:
        samples['verdict_s'] = []
    final = {}
    failures = {'public': 0, 'independent': 0, 'hidden_only': 0}
    for name, task in tasks.items():
        rows = calls(task, policy)
        need(bool(rows), 'empty policy path')
        last = rows[-1]
        final[name] = last['verified']
        failures['public'] += not last['primary']
        failures['independent'] += last['holdout'] is False
        failures['hidden_only'] += last['primary'] and last['holdout'] is False
        samples['calls'].append(len(rows))
        samples['extra_calls'].append(len(rows) - 1)
        samples['retries'].append(sum(r['role'] in ('eager_retry', 'fresh_retry') for r in rows))
        samples['inputs'].append(sum(r['n'] for r in rows))
        samples['outputs'].append(sum(r['out'] for r in rows))
        if timed:
            samples['verdict_s'].append(math.fsum(r['verdict_s'] for r in rows))
    return {'tasks': len(final), 'verified': sum(final.values()), 'failures': failures,
            'tail': {key: _distribution(values) for key, values in samples.items()}}, final


def _paired(control, trial):
    need(control.keys() == trial.keys(), 'task identity drift')
    lost = sum(control[name] and not trial[name] for name in control)
    gained = sum(trial[name] and not control[name] for name in control)
    n = lost + gained
    # Exact two-sided sign test, clustered by unique task, not by attempt/start.
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(lost, gained) + 1)) / (2 ** n))
    return {'lost': lost, 'gained': gained, 'discordant': n, 'exact_two_sided_p': p}


def _analyze(groups, timed):
    need(type(timed) is bool, 'invalid timing authorization')
    result = {}
    screen = timed
    for domain in _DOMAINS:
        views = {start: {policy: _view(groups[start][domain], policy, timed)
                         for policy in _POLICIES} for start in _STARTS}
        names = views['S1']['eager'][1].keys()
        for start in _STARTS:
            for policy in _POLICIES:
                need(views[start][policy][1].keys() == names, 'task identity drift')
        comparisons = {}
        for start in _STARTS:
            comparisons[start] = {}
            for policy in ('fresh', 'insured'):
                comparisons[start][policy] = {}
                summary, final = views[start][policy]
                for baseline in _STARTS:
                    base, reference = views[baseline]['eager']
                    paired = _paired(reference, final)
                    gate = not paired['lost']
                    if timed:
                        gate = gate and summary['tail']['verdict_s']['p90'] <= 1.10 * base['tail']['verdict_s']['p90']
                    paired['passed'] = bool(timed and gate)
                    comparisons[start][policy][baseline] = paired
                    if policy == 'fresh':
                        screen = screen and paired['passed']
        uncertainty = {}
        # A task is solved only when both mirrored starts solve it; each task
        # contributes once to this conservative paired sign test.
        for policy in ('fresh', 'insured'):
            control = {name: all(views[s]['eager'][1][name] for s in _STARTS) for name in names}
            trial = {name: all(views[s][policy][1][name] for s in _STARTS) for name in names}
            uncertainty[policy] = _paired(control, trial)
        result[domain] = {'starts': {s: {p: views[s][p][0] for p in _POLICIES} for s in _STARTS},
                          'comparisons': comparisons, 'paired_both_starts': uncertainty}
    return {'screen': bool(screen), 'domains': result}


def study(source):
    from deep256_dual_inputs import hard

    groups, timed, evidence = hard(source)
    result = _analyze(groups, timed)
    result['evidence_sha256'] = evidence
    return result
