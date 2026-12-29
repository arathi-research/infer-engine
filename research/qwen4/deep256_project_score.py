"""Authenticate project-window receipts and compare each route's own attempts."""
import math

import deep256_campaign as campaign
from deep256_campaign_overlap import TOOL_S, WARM_S, WRITER_S
import deep256_cta_panel as cta
import deep256_hard_panel as hard
from deep256_panel import Invalid, digest, need
import deep256_project_controls as controls
import deep256_project_panel as panel
import deep256_revision_score as revision

_GRADED = cta._BASE_KEYS | {'domain', 'role', 'prior', 'reason', 'primary', 'holdout',
                           'verified', 'verdict_s'}
_LIMIT = 720


def validate_bindings(bindings, cases):
    panel.schedule(panel.ORDER[0], bindings)
    suites = controls.suites()
    roster, links = {}, {}
    for domain in panel.DOMAINS:
        entries = bindings[domain]
        if domain == 'regression':
            tasks = {t.name: t for t in campaign.tasks()[:16]}
            need(len(entries) == 1 and entries[0]['name'] in tasks, 'invalid regression roster')
            expected = [tasks[entries[0]['name']]]
            roles = ('full',)
        else:
            expected = [r.primary.task for r in suites[domain]]
            roles = ('full', 'selected', 'local')
        need(len(entries) == len(expected), 'project roster size drift')
        for entry, task in zip(entries, expected, strict=True):
            need(entry['name'] == task.name, 'project task order drift')
            roster[domain, task.name] = entry
            bodies = {role: panel.body(domain, task.name, role) for role in roles}
            for role in roles:
                binding = entry[role]
                need(binding['request'] == digest(bodies[role]), 'changed project writer')
                # Identical requests are one source, not a second physical writer.
                canonical = next(r for r in roles if bodies[r] == bodies[role])
                revision._link(links, (domain, task.name, canonical), binding)
            for left in roles:
                for right in roles:
                    need((bodies[left] == bodies[right]) == (entry[left] == entry[right]),
                         'inconsistent project render mapping')
    expected = [('warm', 32), *((t.name, campaign.CAP) for t in campaign.tasks()),
                ('tool0', 192), ('tool1', 192)]
    cta._bindings(cases, expected, 1, 131072)
    for binding, body in ((cases[0], campaign.off('Reply with exactly OK.', 32)),
                          (cases[23], campaign.tool_body())):
        need(binding['request'] == digest(body), 'changed project control')
        revision._link(links, (binding['name'],), binding)
    return roster, links


def _graded(rows, domain, entry, role, links, first=None):
    row = next(rows, None)
    name = entry['name']
    need(isinstance(row, dict) and row.keys() == _GRADED and row['domain'] == domain
         and row['role'] == role, 'missing, reordered or malformed project attempt')
    if first is None:
        need(row['prior'] is None, 'feedback on pristine project writer')
        binding = entry[role]
    else:
        base_role = role.removesuffix('_retry')
        base = entry[base_role]
        need(row['prior'] == first['answer'] and cta._sha(row['request']) and cta._sha(row['prompt'])
             and type(row['n']) is int and base['n'] < row['n'] <= campaign.Profile.SOLO.context-campaign.CAP,
             'unbound project retry')
        binding = dict(request=row['request'], render=row['prompt'], n=row['n'], cap=campaign.CAP)
        canonical = next(r for r in ('full', 'selected', 'local') if r in entry and entry[r] == base)
        revision._link(links, (domain, name, canonical, first['answer'], first['reason']), binding)
    cta._receipt(row, dict(binding, name=name), limit=WRITER_S)
    primary, hidden, reason = row['primary'], row['holdout'], row['reason']
    independent = domain != 'regression' or campaign.checks(next(t for t in campaign.tasks() if t.name == name)) == 2
    need(type(primary) is bool and (type(hidden) is bool if independent else hidden is None)
         and row['verified'] is (primary and hidden is not False)
         and isinstance(reason, str) and (reason == '' if primary else reason in hard._reasons(domain))
         and not (hidden is True and reason == 'Return just one python fenced code block.'),
         'invalid project verdict')
    need(cta._real(row['verdict_s'], positive=True) and row['reply_s'] <= row['verdict_s'],
         'invalid project verdict charge')
    return row


def _work(rows, timing):
    result = dict(calls=len(rows), prompt=sum(r['n'] for r in rows), output=sum(r['out'] for r in rows))
    if timing:
        result['verdict_s'] = math.fsum(r['verdict_s'] for r in rows)
    return result


def _read(saved, bindings, cases, roster, links):
    need(isinstance(saved, dict) and saved.keys() == {'label', 'rows', 'wall_s'}
         and saved['label'] in panel.ORDER and isinstance(saved['rows'], list) and len(saved['rows']) >= 2,
         'incomplete project start')
    warm, *graded, tool = panel.rows(saved)
    for row, binding, limit in ((warm, cases[0], WARM_S), (tool, cases[23], TOOL_S)):
        cta._receipt(row, binding, limit=limit)
        need(row.keys() == cta._BASE_KEYS, 'unexpected project control fields')
    rows = iter(graded)
    groups = {domain: {} for domain in panel.DOMAINS}
    for domain, name, role in panel.schedule(saved['label'], bindings):
        task = groups[domain].setdefault(name, {})
        entry = roster[domain, name]
        need(role not in task, 'duplicate project writer')
        first = task[role] = _graded(rows, domain, entry, role, links)
        if role in ('full', 'selected') and not first['primary']:
            retry = role + '_retry'
            task[retry] = _graded(rows, domain, entry, retry, links, first)
    for _ in rows:
        raise Invalid('unexpected extra project attempt')
    for domain in panel.DOMAINS:
        if domain == 'regression':
            continue
        for name, task in groups[domain].items():
            entry = roster[domain, name]
            if entry['selected'] == entry['local']:
                need('local' not in task, 'duplicate identical local writer')
                task['local'] = task['selected']
            else:
                need('local' in task, 'missing local writer')
    wall = saved['wall_s']
    physical = _work(graded, True)
    need(cta._real(wall, positive=True) and wall <= _LIMIT and physical['verdict_s'] <= wall + 1e-6,
         'invalid project wall time')
    return groups, dict(physical, wall_s=wall, overhead_s=max(0., wall-physical['verdict_s']))


def validate(saved, bindings, cases):
    _read(saved, bindings, cases, *validate_bindings(bindings, cases))


def read(arms, bindings, cases):
    need(isinstance(arms, dict) and arms.keys() == set(panel.ORDER), 'missing project start')
    roster, links = validate_bindings(bindings, cases)
    groups, physical = {}, {}
    for label in panel.ORDER:
        need(isinstance(arms[label], dict) and arms[label].get('label') == label, 'project start drift')
        groups[label], physical[label] = _read(arms[label], bindings, cases, roster, links)
    need(sum(p['wall_s'] for p in physical.values()) <= _LIMIT, 'project bracket exceeds work budget')
    return groups, physical


def calls(task, route):
    need(route in ('full', 'selected', 'local'), 'unknown project route')
    first = task[route]
    if route == 'local' or first['primary']:
        return (first,)
    return first, task[route + '_retry']


def _policy(tasks, route, timing):
    charged, final, firsts = [], {}, []
    for name, task in tasks.items():
        path = calls(task, route)
        firsts.append(path[0])
        charged.extend(path)
        final[name] = path[-1]
    result = dict(_work(charged, timing), verified=sum(r['verified'] for r in final.values()),
                  primary=sum(r['primary'] for r in final.values()),
                  independent=sum(r['holdout'] is True for r in final.values()),
                  independent_fails=sum(r['holdout'] is False for r in final.values()),
                  hidden_only=sum(r['primary'] and r['holdout'] is False for r in final.values()),
                  fallbacks=sum(not r['primary'] for r in firsts) if route != 'local' else 0)
    if timing:
        result['verified_per_hour'] = 3600 * result['verified'] / result['verdict_s']
    return result, final


def _contrast(control, trial, timing):
    base, old = control
    item, new = trial
    need(old.keys() == new.keys(), 'unpaired project identities')
    changes = revision._changes(old, new)
    extra_hidden = sum(not (old[n]['primary'] and old[n]['holdout'] is False)
                       and r['primary'] and r['holdout'] is False for n, r in new.items())
    gates = dict(no_verified_loss=not changes['lost'], no_additional_hidden_only=extra_hidden == 0,
                 input_saving=4*item['prompt'] <= 3*base['prompt'])
    result = dict(changes, additional_hidden_only=extra_hidden, gates=gates)
    if timing:
        projected = item['verified'] * base['verdict_s']
        reference = base['verified'] * item['verdict_s']
        result['prompt_saving'] = 1-item['prompt']/base['prompt']
        result['rate_gain'] = (projected-reference)/reference if reference else None
        gates['rate_gain'] = reference > 0 and 10*projected >= 11*reference
    result['passed'] = timing and all(gates.values())
    return result


def score(arms, bindings, cases, *, timing):
    need(type(timing) is bool, 'invalid timing authorization')
    groups, physical = read(arms, bindings, cases)
    if not timing:
        physical = {label: {k: v for k, v in p.items() if k not in ('verdict_s', 'wall_s', 'overhead_s')}
                    for label, p in physical.items()}
    control_match = all(arms['S1']['rows'][i]['answer'] == arms['S2']['rows'][i]['answer'] for i in (0, -1))
    domains, passed = {}, timing and control_match
    for domain in panel.DOMAINS:
        routes = ('full',) if domain == 'regression' else ('full', 'selected', 'local')
        views = {label: {route: _policy(groups[label][domain], route, timing) for route in routes}
                 for label in panel.ORDER}
        summaries = {label: {route: value[0] for route, value in arm.items()} for label, arm in views.items()}
        drift = {route: revision._changes(*(views[label][route][1] for label in panel.ORDER)) for route in routes}
        if domain == 'regression':
            comparisons = {label: dict(solved=all(r['verified'] for r in views[label]['full'][1].values()))
                           for label in panel.ORDER}
            passed &= all(v['solved'] for v in comparisons.values())
        else:
            comparisons = {label: {ref: _contrast(views[ref]['full'], views[label]['selected'], timing)
                                   for ref in panel.ORDER} for label in panel.ORDER}
            passed &= all(pair['passed'] for group in comparisons.values() for pair in group.values())
        domains[domain] = dict(arms=summaries, drift=drift, comparisons=comparisons)
    return dict(passed=bool(passed), control_match=control_match, physical=physical, domains=domains)
