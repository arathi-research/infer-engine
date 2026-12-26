"""Offline first-attempt trigger stability; no retry or speed attribution."""
from collections import Counter
from itertools import combinations

import deep256_campaign as campaign
import deep256_campaign_effort as effort
import deep256_campaign_overlap as overlap
from deep256_panel import need


_SERIAL = ('writer1', 'A1', 'A2')
_METRICS = ('answer', 'generated', 'draft', 'primary', 'route', 'verified', 'code', 'holdout')


def _case(row, binding, index, effort_writer):
    need(isinstance(row, dict) and isinstance(row.get('native'), dict), 'invalid case')
    need(all(row.get(k) == binding[v] for k, v in
             (('name', 'name'), ('request', 'request'), ('prompt', 'render'), ('n', 'n'))),
         'unmatched writer request or render')
    if effort_writer:
        need(row.get('event') == 'writer' and row.get('cap') == binding['cap'], 'not an effort writer')
    n, out, cached, thought = (row.get(k) for k in ('n', 'out', 'cached', 'thought'))
    native = row['native']
    need(all(type(v) is int for v in (n, out, cached, thought)) and n > 0 and
         0 < out <= binding['cap'] and cached == thought == 0 and row.get('finish') == 'stop' and
         all(type(native.get(k)) is int for k in ('prompt_n', 'predicted_n', 'cache_n')) and
         (native['prompt_n'], native['predicted_n'], native['cache_n']) == (n, out, 0),
         'invalid writer counts, cache, reasoning or finish')
    need(isinstance(row.get('answer'), str) and len(row['answer']) == 64 and
         all(ch in '0123456789abcdef' for ch in row['answer']), 'invalid answer digest')
    present = tuple(k in native for k in ('draft_n', 'draft_n_accepted'))
    need(present[0] == present[1], 'incomplete draft counts')
    draft = None
    if present[0]:
        draft = (native['draft_n'], native['draft_n_accepted'])
        need(all(type(v) is int and v >= 0 for v in draft) and draft[1] <= draft[0],
             'invalid draft counts')
    primary = row.get('primary_ok' if effort_writer else 'primary')
    verified, holdout, code = (row.get(k) for k in ('verified', 'holdout', 'code'))
    required = campaign.checks(campaign.tasks()[index]) == 2
    need(type(primary) is bool and type(verified) is bool and
         (type(holdout) is bool if required else holdout is None) and
         verified == (primary and holdout is not False) and
         (code == ('pass' if verified else 'holdout') if primary else code in overlap.FAILURES),
         'invalid verdict relationship')
    if effort_writer:
        feedback = row.get('feedback')
        need((feedback is None if primary else feedback in (effort.FEEDBACK if index < 16 else ('neutral',))),
             'invalid primary feedback')
        if not primary and index < 16:
            need(code == (feedback if feedback in overlap.FAILURES else 'format'), 'feedback and code disagree')
    else:
        feedback = None if primary else ('neutral' if index >= 16 else code)
    route = effort.retry_route(feedback)
    return dict(answer=row['answer'], generated=out, draft=draft, primary=primary, route=route,
                verified=verified, code=code, holdout=holdout)


def _changes(names, columns, predicate):
    result = {}
    for metric in _METRICS:
        changed = [name for name, values in zip(names, columns, strict=True)
                   if predicate([value[metric] for value in values])]
        result[metric] = dict(count=len(changed), tasks=changed)
    return result


def analyze(writers, panels, manifest):
    """Compare three serial writer panels and the separate pipelined treatment.

    Inputs are authenticated and externally rescored; only the case contents are checked here.
    Returned task names are public; response hashes and request data are never returned.
    """
    roster = campaign.tasks()
    need(isinstance(manifest, list) and len(manifest) == 25 and
         all(isinstance(r, dict) for r in manifest) and
         [r.get('name') for r in manifest] == ['warm', *(t.name for t in roster), 'tool0', 'tool1'] and
         isinstance(writers, list) and len(writers) == 22 and isinstance(panels, dict) and
         set(panels) == {'A1', 'B', 'A2'}, 'invalid manifest or panel roster')
    bindings = manifest[1:23]
    need(all(type(b.get('n')) is int and b['n'] > 0 and b.get('cap') == campaign.CAP and
             isinstance(b.get('request'), str) and isinstance(b.get('render'), str) for b in bindings),
         'invalid writer bindings')
    sources = {'writer1': writers}
    for label in ('A1', 'B', 'A2'):
        need(isinstance(panels[label], dict) and isinstance(panels[label].get('cases'), list) and
             len(panels[label]['cases']) == 22, 'invalid overlap cases')
        sources[label] = panels[label]['cases']
    names = [b['name'] for b in bindings]
    normalized = {label: [_case(row, binding, i, label == 'writer1')
                          for i, (row, binding) in enumerate(zip(rows, bindings, strict=True))]
                  for label, rows in sources.items()}
    all_columns = list(zip(*(normalized[label] for label in ('writer1', 'A1', 'A2', 'B')), strict=True))
    need(all(len({v['draft'] is None for v in values}) == 1 for values in all_columns),
         'incomparable draft count availability')
    serial = [values[:3] for values in all_columns]
    changed = lambda values: len(set(values)) > 1
    serial_changes = _changes(names, serial, changed)
    pairs = {f'{a}_vs_{b}': _changes(names, list(zip(normalized[a], normalized[b], strict=True)), changed)
             for a, b in combinations(_SERIAL, 2)}
    b_only = _changes(names, all_columns, lambda v: all(v[3] != control for control in v[:3]))
    stable_count = 22 - serial_changes['route']['count']
    ever_failed = [values for values in serial if any(not v['primary'] for v in values)]
    stable_failed = sum(len({v['route'] for v in values}) == 1 for values in ever_failed)
    totals = {}
    for label, rows in normalized.items():
        routes = Counter(r['route'] for r in rows)
        failures = Counter(r['code'] for r in rows if not r['primary'])
        totals[label] = dict(primary_pass=sum(r['primary'] for r in rows),
                             primary_failure=sum(not r['primary'] for r in rows),
                             verified=sum(r['verified'] for r in rows),
                             routes={k: routes[k] for k in ('none', 'off', 'low')},
                             failure_codes=dict(sorted(failures.items())),
                             holdout_pass=sum(r['holdout'] is True for r in rows),
                             holdout_failure=sum(r['holdout'] is False for r in rows),
                             draft_available=sum(r['draft'] is not None for r in rows))
    return dict(stable=stable_count == 22, totals=totals,
                trigger_stability=dict(stable_all=stable_count, total_all=22,
                                       stable_ever_failed=stable_failed, total_ever_failed=len(ever_failed)),
                serial=dict(sources=list(_SERIAL), changes=serial_changes, pairs=pairs),
                treatment=dict(source='B', reference=list(_SERIAL),
                               definition='B differs from every serial control', changes=b_only))
