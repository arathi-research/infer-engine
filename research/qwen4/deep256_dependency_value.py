"""Paired pristine-answer value of selected project context, not a speed test."""
from math import comb

from deep256_panel import need
import deep256_revision_budget as revision

_STARTS = ('S1', 'S2')
_DOMAINS = ('library', 'telemetry')
_ROUTES = ('full', 'selected', 'local')
_STRATA = ('local', 'direct', 'transitive')
_CONTRASTS = (('selected', 'local'), ('selected', 'full'), ('local', 'full'))


def _silent(row):
    return row['primary'] and not row['holdout']


def _shared_local(task):
    return task['local']['request'] == task['selected']['request']


def _pristine(task):
    need(isinstance(task, dict), 'invalid project task')
    for route in _ROUTES:
        row = task.get(route)
        need(isinstance(row, dict) and all(k in row for k in ('prior', 'reason')) and
             row['prior'] is None and all(type(row.get(k)) is bool for k in ('primary', 'holdout', 'verified')) and
             isinstance(row['reason'], str) and (row['reason'] == '' if row['primary'] else row['reason'] in revision._REASONS) and
             row['verified'] == (row['primary'] and row['holdout']) and
             all(type(row.get(k)) is int and row[k] > 0 for k in ('n', 'out')) and
             all(isinstance(row.get(k), str) and row[k] for k in ('request', 'answer')),
             'invalid pristine project row')
    shared = _shared_local(task)
    if shared:
        need(task['local'] == task['selected'], 'shared request has two project observations')
    for route in _ROUTES:
        need(task[route].get('role') == ('selected' if route == 'local' and shared else route),
             'wrong pristine project role')


def _output_work(shorter, reduced):
    return dict(shorter_inputs=shorter, shorter_input_and_output=reduced,
                shorter_output_fraction=reduced / shorter if shorter else None)


def _start(tasks):
    shared = sum(_shared_local(task) for task in tasks)
    routes = {}
    for route in _ROUTES:
        rows = [task[route] for task in tasks]
        # Costs and grades describe each policy; observations count actual generations.
        routes[route] = dict(observations=len(rows) - (shared if route == 'local' else 0),
                             primary=sum(r['primary'] for r in rows), independent=sum(r['holdout'] for r in rows),
                             verified=sum(r['verified'] for r in rows), silent_misses=sum(map(_silent, rows)),
                             inputs=sum(r['n'] for r in rows), outputs=sum(r['out'] for r in rows))
    contrasts = {}
    for trial, base in _CONTRASTS:
        may_alias = (trial, base) == ('selected', 'local')
        pairs = [(task[trial], task[base]) for task in tasks if not (may_alias and _shared_local(task))]
        same = sum(t['answer'] == b['answer'] for t, b in pairs)
        shorter = sum(t['n'] < b['n'] for t, b in pairs)
        contrasts[f'{trial}_vs_{base}'] = dict(
            distinct_pairs=len(pairs), shared_observations=len(tasks) - len(pairs),
            same_answer=same, changed_answer=len(pairs) - same,
            independent_gains=sum(t['holdout'] and not b['holdout'] for t, b in pairs),
            independent_losses=sum(b['holdout'] and not t['holdout'] for t, b in pairs),
            rescues=sum(t['verified'] and not b['verified'] for t, b in pairs),
            regressions=sum(b['verified'] and not t['verified'] for t, b in pairs),
            added_silent_misses=sum(_silent(t) and not _silent(b) for t, b in pairs),
            cleared_silent_misses=sum(_silent(b) and not _silent(t) for t, b in pairs),
            **_output_work(shorter, sum(t['n'] < b['n'] and t['out'] < b['out'] for t, b in pairs)))
    return dict(observations=3 * len(tasks) - shared, routes=routes, contrasts=contrasts)


def _sign(gained, lost):
    # Descriptive exact paired binomial for both-start solves, one vote per task.
    n = gained + lost
    p = min(1.0, sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2**(n - 1)) if n else None
    return dict(gained=gained, lost=lost, discordant=n, exact_two_sided_p=p)


def _paired(tasks, trial, base):
    gained = lost = rescues = regressions = added = cleared = 0
    shared = changed = stable_changed = shorter = reduced = 0
    for first, second in tasks:
        if (trial, base) == ('selected', 'local') and _shared_local(first):
            shared += 1
            continue
        t1, t2, b1, b2 = first[trial], second[trial], first[base], second[base]
        ts, bs = (t1['verified'], t2['verified']), (b1['verified'], b2['verified'])
        gained += all(ts) and not all(bs)
        lost += all(bs) and not all(ts)
        rescues += all(ts) and not any(bs)
        regressions += all(bs) and not any(ts)
        added += _silent(t1) and _silent(t2) and not (_silent(b1) or _silent(b2))
        cleared += _silent(b1) and _silent(b2) and not (_silent(t1) or _silent(t2))
        differs = t1['answer'] != b1['answer'] and t2['answer'] != b2['answer']
        changed += differs
        stable_changed += differs and t1['answer'] == t2['answer'] and b1['answer'] == b2['answer']
        short = t1['n'] < b1['n'] and t2['n'] < b2['n']
        shorter += short
        reduced += short and t1['out'] < b1['out'] and t2['out'] < b2['out']
    return dict(distinct_tasks=len(tasks) - shared, shared_tasks=shared, sign=_sign(gained, lost),
                robust_rescues=rescues, robust_regressions=regressions,
                answer_changes_in_both_starts=changed, stable_answer_changes=stable_changed,
                robust_added_silent_misses=added, robust_cleared_silent_misses=cleared,
                **_output_work(shorter, reduced))


def _summary(tasks):
    return dict(tasks=len(tasks),
                starts={start: _start([task[i] for task in tasks]) for i, start in enumerate(_STARTS)},
                robust_silent_misses={r: sum(_silent(a[r]) and _silent(b[r]) for a, b in tasks) for r in _ROUTES},
                paired_both_starts={f'{trial}_vs_{base}': _paired(tasks, trial, base)
                                    for trial, base in _CONTRASTS})


def _analyze(groups, required):
    need(isinstance(groups, dict) and groups.keys() == set(_STARTS), 'wrong project starts')
    need(all(isinstance(groups[s], dict) and all(isinstance(groups[s].get(d), dict) for d in _DOMAINS)
             for s in _STARTS), 'missing project domain')
    strata = {kind: [] for kind in _STRATA}
    for domain in _DOMAINS:
        a, b = (groups[s][domain] for s in _STARTS)
        need(a and a.keys() == b.keys(), 'project task identity drift')
        for name, first in a.items():
            second = b[name]
            _pristine(first)
            _pristine(second)
            need(all(first[r]['request'] == second[r]['request'] and first[r]['n'] == second[r]['n']
                     for r in _ROUTES), 'project request identity drift')
            dependencies = required(domain, name)
            need(isinstance(dependencies, tuple), 'invalid project dependency closure')
            strata[_STRATA[min(len(dependencies), 2)]].append((first, second))
    aggregate = _summary([pair for pairs in strata.values() for pair in pairs])
    views = {kind: _summary(pairs) for kind, pairs in strata.items()}
    # A descriptive lead requires a replicated rescue on a dependency task,
    # no new first-answer losses versus either control, and less input than full.
    screen = any(views[k]['paired_both_starts']['selected_vs_local']['robust_rescues'] for k in _STRATA[1:])
    for start in aggregate['starts'].values():
        routes = start['routes']
        screen &= routes['selected']['inputs'] < routes['full']['inputs'] and all(
            not c['regressions'] and not c['added_silent_misses']
            for c in (start['contrasts']['selected_vs_local'], start['contrasts']['selected_vs_full']))
    return dict(screen=screen, aggregate=aggregate, strata=views)


def study(source):
    from deep256_project_controls import required
    from deep256_select_inputs import project

    groups, _, evidence = project(source)
    return dict(_analyze(groups, required), evidence_sha256=evidence)
