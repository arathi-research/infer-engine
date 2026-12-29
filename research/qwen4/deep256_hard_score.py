"""Validate hard-panel receipts and replay the three observed policy paths."""
import math

import deep256_campaign as campaign
from deep256_campaign_overlap import TOOL_S, WARM_S, WRITER_S
import deep256_cta_panel as cta
import deep256_hard_controls as controls
import deep256_hard_panel as panel
from deep256_panel import Invalid, digest, need
import deep256_revision_score as revision

_GRADED = cta._BASE_KEYS | {'domain', 'role', 'prior', 'reason', 'primary', 'holdout',
                           'verified', 'verdict_s', 'probe'}
_POLICIES = ('eager', 'fresh', 'insured')
_LIMIT = 720


def validate_bindings(bindings, cases):
    panel.schedule(panel.ORDER[0], bindings)
    groups = controls.suites()
    need(set(bindings) == set(panel.DOMAINS), 'hard domain drift')
    roster, links = {}, {}
    for domain in panel.DOMAINS:
        entries = bindings[domain]
        if domain == 'regression':
            tasks = {task.name: task for task in campaign.tasks()[:16]}
            need(len(entries) == 1 and entries[0]['name'] in tasks, 'invalid regression task')
            expected = [tasks[entries[0]['name']]]
        else:
            expected = [record.primary.task for record in groups[domain]]
        need(len(entries) == len(expected), 'hard roster size drift')
        for entry, task in zip(entries, expected, strict=True):
            need(entry['name'] == task.name and entry['full']['n'] > entry['short']['n'],
                 'hard task or history drift')
            roster[domain, task.name] = entry
            for role in ('short', 'full'):
                binding = entry[role]
                need(binding['request'] == digest(panel.body(domain, task.name, role)), 'changed hard writer')
                revision._link(links, (domain, task.name, role), binding)
    expected = [('warm', 32), *((t.name, campaign.CAP) for t in campaign.tasks()), ('tool0', 192), ('tool1', 192)]
    cta._bindings(cases, expected, 1, 131072)
    for binding, body in ((cases[0], campaign.off('Reply with exactly OK.', 32)),
                          (cases[23], campaign.tool_body())):
        need(binding['request'] == digest(body), 'changed hard control')
        revision._link(links, (binding['name'],), binding)
    return roster, links


def _graded(rows, domain, entry, role, links, first=None):
    row = next(rows, None)
    name = entry['name']
    need(isinstance(row, dict) and row.keys() == _GRADED and row['domain'] == domain and row['role'] == role,
         'missing, reordered or malformed hard attempt')
    if role in ('full', 'short', 'fresh_full'):
        need(row['prior'] is None, 'feedback on pristine writer')
        binding = entry['short' if role == 'short' else 'full']
    else:
        need(first is not None and row['prior'] == first['answer'] and cta._sha(row['request'])
             and cta._sha(row['prompt']) and type(row['n']) is int
             and entry['full']['n'] < row['n'] <= campaign.Profile.SOLO.context-campaign.CAP,
             'unbound hard retry')
        binding = dict(request=row['request'], render=row['prompt'], n=row['n'], cap=campaign.CAP)
        revision._link(links, (domain, name, 'revise_full', first['answer'], first['reason']), binding)
    cta._receipt(row, dict(binding, name=name), limit=WRITER_S)
    primary, hidden, reason = row['primary'], row['holdout'], row['reason']
    independent = domain != 'regression' or campaign.checks(next(t for t in campaign.tasks() if t.name == name)) == 2
    need(type(primary) is bool and (type(hidden) is bool if independent else hidden is None)
         and row['verified'] is (primary and hidden is not False)
         and isinstance(reason, str) and (reason == '' if primary else reason in panel._reasons(domain))
         and not (hidden is True and reason == 'Return just one python fenced code block.'),
         'invalid hard verdict')
    need((type(row['probe']) is bool if domain != 'regression' and role in ('full', 'short')
          else row['probe'] is None), 'invalid hard probe')
    need(cta._real(row['verdict_s'], positive=True) and row['reply_s'] <= row['verdict_s'],
         'invalid hard verdict charge')
    return row


def _read(saved, bindings, cases, roster, links):
    need(isinstance(saved, dict) and saved.keys() == {'label', 'rows', 'wall_s'}
         and saved['label'] in panel.ORDER and isinstance(saved['rows'], list) and len(saved['rows']) >= 2,
         'incomplete hard start')
    warm, *graded, tool = panel.rows(saved)
    for row, binding, limit in ((warm, cases[0], WARM_S), (tool, cases[23], TOOL_S)):
        cta._receipt(row, binding, limit=limit)
        need(row.keys() == cta._BASE_KEYS, 'unexpected hard control fields')
    rows = iter(graded)
    groups = {domain: {} for domain in panel.DOMAINS}
    for domain, name, role in panel.schedule(saved['label'], bindings):
        task = groups[domain].setdefault(name, {})
        entry = roster[domain, name]
        first = task[role] = _graded(rows, domain, entry, role, links)
        if not first['primary']:
            retry = 'eager_retry' if role == 'full' else 'fresh_full'
            task[retry] = _graded(rows, domain, entry, retry, links, first)
            if retry == 'fresh_full' and not task[retry]['primary']:
                task['fresh_retry'] = _graded(rows, domain, entry, 'fresh_retry', links, task[retry])
    for _ in rows:
        raise Invalid('unexpected extra hard attempt')
    wall = saved['wall_s']
    physical = _work(graded, timing=True)
    need(cta._real(wall, positive=True) and wall <= _LIMIT and physical['verdict_s'] <= wall + 1e-6,
         'invalid hard wall time')
    return groups, dict(physical, wall_s=wall, overhead_s=max(0., wall-physical['verdict_s']))


def validate(saved, bindings, cases):
    _read(saved, bindings, cases, *validate_bindings(bindings, cases))


def read(arms, bindings, cases):
    need(isinstance(arms, dict) and arms.keys() == set(panel.ORDER), 'missing hard start')
    roster, links = validate_bindings(bindings, cases)
    groups, physical = {}, {}
    for label in panel.ORDER:
        need(isinstance(arms[label], dict) and arms[label].get('label') == label, 'hard start drift')
        groups[label], physical[label] = _read(arms[label], bindings, cases, roster, links)
    need(sum(p['wall_s'] for p in physical.values()) <= _LIMIT, 'hard bracket exceeds work budget')
    return groups, physical


def _work(rows, timing):
    result = dict(calls=len(rows), prompt=sum(r['n'] for r in rows), output=sum(r['out'] for r in rows))
    if timing:
        result['verdict_s'] = math.fsum(r['verdict_s'] for r in rows)
    return result


def calls(task, policy):
    """Select observed calls using only the preceding public result."""
    need(policy in _POLICIES, 'unknown hard policy')
    first = task['full' if policy == 'eager' else 'short']
    if first['primary']:
        return (first,)
    second = task['eager_retry' if policy == 'eager' else 'fresh_full']
    if policy == 'insured' and not second['primary']:
        return first, second, task['fresh_retry']
    return first, second


def _policy(tasks, policy, timing):
    charged, final, firsts = [], {}, []
    for name, task in tasks.items():
        path = calls(task, policy)
        firsts.append(path[0])
        charged.extend(path)
        final[name] = path[-1]
    result = dict(_work(charged, timing), verified=sum(r['verified'] for r in final.values()),
                  primary=sum(r['primary'] for r in final.values()),
                  independent=sum(r['holdout'] is True for r in final.values()),
                  hidden_only=sum(r['primary'] and r['holdout'] is False for r in final.values()),
                  first_hidden_only=sum(r['primary'] and r['holdout'] is False for r in firsts),
                  fallbacks=sum(not r['primary'] for r in firsts))
    if timing:
        result['verified_per_hour'] = 3600 * result['verified'] / result['verdict_s']
    return result, final


def _contrast(control, trial, timing):
    base, old = control
    item, new = trial
    changes = revision._changes(old, new)
    gates = dict(no_verified_loss=not changes['lost'], input_saving=4*item['prompt'] <= 3*base['prompt'])
    result = dict(changes, prompt_saving=1-item['prompt']/base['prompt'], gates=gates)
    if timing:
        projected = item['verified'] * base['verdict_s']
        reference = base['verified'] * item['verdict_s']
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
    controls_match = all(arms['S1']['rows'][i]['answer'] == arms['S2']['rows'][i]['answer']
                         for i in (0, -1))
    domains, passed = {}, {'fresh': timing and controls_match, 'insured': timing and controls_match}
    for domain in panel.DOMAINS:
        views = {label: {p: _policy(groups[label][domain], p, timing) for p in _POLICIES}
                 for label in panel.ORDER}
        summaries = {label: {p: v[0] for p, v in arm.items()} for label, arm in views.items()}
        drift = {p: revision._changes(*(views[label][p][1] for label in panel.ORDER)) for p in _POLICIES}
        comparisons = {}
        for policy in ('fresh', 'insured'):
            comparisons[policy] = {}
            for label in panel.ORDER:
                if domain == 'regression':
                    solved = all(row['verified'] for row in views[label][policy][1].values())
                    comparisons[policy][label] = dict(preserved=solved)
                    passed[policy] &= solved
                else:
                    against = {ref: _contrast(views[ref]['eager'], views[label][policy], timing)
                               for ref in panel.ORDER}
                    comparisons[policy][label] = dict(against=against, stronger_eager=all(x['passed'] for x in against.values()))
                    passed[policy] &= comparisons[policy][label]['stronger_eager']
            if domain != 'regression':
                exposed = sum(views[label][policy][0]['fallbacks'] for label in panel.ORDER) >= 3
                comparisons[policy]['exposed'] = exposed
                passed[policy] &= exposed
        domains[domain] = dict(arms=summaries, drift=drift, comparisons=comparisons)
    return dict(primary='fresh', passed=passed['fresh'], policy_passed=passed, control_match=controls_match,
                physical=physical, domains=domains)
