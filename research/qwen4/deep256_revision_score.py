"""Replay the cold revision bracket; charge only a policy's own attempts."""
import math

import deep256_campaign as campaign
import deep256_campaign_guard as guard
from deep256_campaign_overlap import TOOL_S, WARM_S, WRITER_S
import deep256_cta_panel as cta
from deep256_panel import Invalid, digest, need
import deep256_repair_power as power
import deep256_revision_budget as budget
import deep256_revision_panel as panel

_EAGER = 'eager_retry'
_PRIMARY = 'feedback_full'
_BRACKET_S = guard.ENGINE_CAP - guard.RESERVE
_CANDIDATES = tuple(policy for policy in budget.POLICIES if policy != _EAGER)
_GRADED = cta._BASE_KEYS | {'domain', 'role', 'prior', 'reason', 'primary', 'holdout', 'verified', 'verdict_s'}


def _link(links, source, binding):
    # Erased answers cannot be re-rendered. Identical task/route/feedback must
    # nevertheless have identical cold inputs, and distinct sources cannot alias.
    request, render, n = (binding[k] for k in ('request', 'render', 'n'))
    value = request, render, n
    need(links.setdefault(source, value) == value and links.setdefault(request, source) == source
         and links.setdefault(render, source) == source, 'inconsistent revision input linkage')


def validate_bindings(bindings, cases):
    """Check frozen requests against the current ordered tasks before either start."""
    panel.schedule(panel.ORDER[0], bindings)  # checks the schema before returning the iterator
    groups = power.suites()
    need(tuple(bindings) == tuple(groups), 'revision domain order drift')
    links, roster = {}, {}
    for domain, group in groups.items():
        for entry, record in zip(bindings[domain], group, strict=True):
            task = record.primary.task
            need(entry['name'] == task.name and entry['full']['n'] > entry['short']['n'],
                 'revision task or history drift')
            roster[domain, task.name] = entry
            for role in ('short', 'full'):
                binding = entry[role]
                need(binding['request'] == digest(budget.body(group, task, role)), 'changed frozen writer')
                _link(links, (domain, task.name, role), binding)
    expected = [('warm', 32), *((t.name, campaign.CAP) for t in campaign.tasks()), ('tool0', 192), ('tool1', 192)]
    cta._bindings(cases, expected, 1, 131072)
    for binding, body in ((cases[0], campaign.off('Reply with exactly OK.', 32)), (cases[23], campaign.tool_body())):
        need(binding['request'] == digest(body), 'changed revision control')
        _link(links, (binding['name'],), binding)
    return roster, links


def _graded(rows, domain, entry, role, links, first=None):
    row = next(rows, None)
    name = entry['name']
    need(isinstance(row, dict) and row.keys() == _GRADED and row['domain'] == domain and row['role'] == role,
         'missing, reordered or malformed revision attempt')
    if first is None or role == 'fresh_full':
        need(row['prior'] is None, 'feedback on pristine writer')
        binding = entry['full' if role == 'fresh_full' else role]
    else:
        route = budget.POLICIES[role][1]
        base = entry[route.removeprefix('revise_')]
        need(row['prior'] == first['answer'] and cta._sha(row['request']) and cta._sha(row['prompt'])
             and type(row['n']) is int and base['n'] < row['n'] <= campaign.Profile.SOLO.context-campaign.CAP,
             'unbound revision parent or context')
        binding = dict(request=row['request'], render=row['prompt'], n=row['n'], cap=campaign.CAP)
        _link(links, (domain, name, route, first['answer'], first['reason']), binding)
    cta._receipt(row, dict(binding, name=name), limit=WRITER_S)
    reason, primary, hidden = row['reason'], row['primary'], row['holdout']
    need(type(primary) is bool and type(hidden) is bool and row['verified'] is (primary and hidden)
         and isinstance(reason, str) and (reason == '' if primary else reason in budget._REASONS)
         and not (hidden and reason == 'Return just one python fenced code block.'), 'invalid revision verdict')
    need(cta._real(row['verdict_s'], positive=True) and row['reply_s'] <= row['verdict_s'],
         'invalid through-verdict charge')
    return row


def _read(saved, bindings, cases, roster, links):
    need(isinstance(saved, dict) and saved.keys() == {'label', 'rows', 'wall_s'} and saved['label'] in panel.ORDER
         and isinstance(saved['rows'], list) and len(saved['rows']) >= 2, 'incomplete revision start')
    warm, *graded, tool = panel.rows(saved)
    for row, binding, limit in ((warm, cases[0], WARM_S), (tool, cases[23], TOOL_S)):
        cta._receipt(row, binding, limit=limit)
        need(row.keys() == cta._BASE_KEYS, 'unexpected revision control fields')
    rows = iter(graded)
    groups = {domain: {} for domain in bindings}
    for domain, name, role, fallbacks in panel.schedule(saved['label'], bindings):
        task = groups[domain].setdefault(name, {})
        entry = roster[domain, name]
        first = task[role] = _graded(rows, domain, entry, role, links)
        if not first['primary']:
            for retry in fallbacks:
                task[retry] = _graded(rows, domain, entry, retry, links, first)
            if role == 'short':
                need(task['feedback_full']['n'] > task['feedback_short']['n'], 'feedback history missing or swapped')
    for _ in rows:
        raise Invalid('unexpected extra revision attempt')
    wall = saved['wall_s']
    need(cta._real(wall, positive=True) and wall <= _BRACKET_S and all(r['verdict_s'] <= wall for r in graded),
         'invalid revision wall time')
    physical = _work(graded)
    need(physical['verdict_s'] <= wall + 1e-6, 'overlapping revision charges')
    return groups, dict(physical, wall_s=wall, overhead_s=max(0., wall-physical['verdict_s']))


def validate(saved, bindings, cases):
    _read(saved, bindings, cases, *validate_bindings(bindings, cases))


def _work(rows):
    return dict(calls=len(rows), prompt=sum(r['n'] for r in rows), output=sum(r['out'] for r in rows),
                verdict_s=math.fsum(r['verdict_s'] for r in rows))


def _counts(rows):
    return dict(primary=sum(r['primary'] for r in rows), independent=sum(r['holdout'] for r in rows),
                verified=sum(r['verified'] for r in rows))


def _policy(tasks, policy):
    first = budget.POLICIES[policy][0]
    writers = [task[first] for task in tasks.values()]
    retries = [task[policy] for task in tasks.values() if not task[first]['primary']]
    final = {name: task.get(policy, task[first]) for name, task in tasks.items()}
    totals = dict(**_work(writers + retries), **_counts(final.values()), first=_counts(writers),
                  retries=len(retries), retry=_counts(retries))
    rate = 3600 * totals['verified'] / totals['verdict_s']
    need(math.isfinite(rate), 'invalid verified rate')
    return dict(totals, verified_per_hour=rate), final


def _changes(left, right):
    def changed(key):
        return sum(row[key] != right[name][key] for name, row in left.items())

    return dict(lost=sum(row['verified'] and not right[name]['verified'] for name, row in left.items()),
                gained=sum(not row['verified'] and right[name]['verified'] for name, row in left.items()),
                primary_changed=changed('primary'), independent_changed=changed('holdout'), answers_changed=changed('answer'))


def _contrast(control, trial):
    base, old = control
    item, new = trial
    changes = _changes(old, new)
    projected = item['verified'] * base['verdict_s']
    reference = base['verified'] * item['verdict_s']
    gain = (projected-reference)/reference if reference else None
    need(gain is None or math.isfinite(gain), 'invalid revision rate comparison')
    gates = dict(positive_eager=base['verified'] > 0, short_failure_exposed=item['retries'] > 0,
                 no_verified_loss=not changes['lost'], input_saving=4*item['prompt'] <= 3*base['prompt'],
                 rate_gain=reference > 0 and 10*projected >= 11*reference)
    return dict(**changes, prompt_saving=1-item['prompt']/base['prompt'], rate_gain=gain,
                gates=gates, passed=all(gates.values()))


def score(arms, bindings, cases):
    need(isinstance(arms, dict) and arms.keys() == set(panel.ORDER), 'missing or unexpected revision start')
    roster, links = validate_bindings(bindings, cases)
    groups, physical = {}, {}
    for label in panel.ORDER:
        saved = arms[label]
        need(isinstance(saved, dict) and saved.get('label') == label, 'revision start order drift')
        groups[label], physical[label] = _read(saved, bindings, cases, roster, links)
    need(sum(arm['wall_s'] for arm in physical.values()) <= _BRACKET_S, 'revision bracket exceeds work budget')

    domains, reasons = {}, []
    passed = dict.fromkeys(_CANDIDATES, True)
    for domain in bindings:
        views = {label: {p: _policy(groups[label][domain], p) for p in budget.POLICIES} for label in panel.ORDER}
        summaries = {label: {p: view[0] for p, view in arm.items()} for label, arm in views.items()}
        drift = {p: _changes(*(views[label][p][1] for label in panel.ORDER)) for p in budget.POLICIES}
        comparisons = {}
        for policy in _CANDIDATES:
            comparisons[policy] = {}
            for label, arm in views.items():
                # Passing both references requires the union of eager fixes, the
                # lower prompt bill and the higher hourly rate, even if split.
                against = {ref: _contrast(control[_EAGER], arm[policy]) for ref, control in views.items()}
                stronger = all(pair['passed'] for pair in against.values())
                comparisons[policy][label] = dict(against=against, same_start=against[label]['passed'],
                                                  stronger_eager=stronger)
                passed[policy] &= stronger
                if policy == _PRIMARY:
                    for ref, pair in against.items():
                        failed = [key for key, ok in pair['gates'].items() if not ok]
                        if failed:
                            reasons.append(f'{domain} {label} vs {ref}: ' + ', '.join(failed))
        domains[domain] = dict(arms=summaries, drift=drift, comparisons=comparisons)
    return dict(primary=_PRIMARY, passed=passed[_PRIMARY], reasons=reasons, policy_passed=passed,
                physical=physical, domains=domains)
