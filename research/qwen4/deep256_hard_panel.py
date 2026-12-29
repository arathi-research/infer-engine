"""Collect mirrored cold writers, public-triggered retries, and separate probe verdicts."""
from functools import partial
from time import monotonic as now

import deep256_campaign as c
import deep256_campaign_mtp as mtp
from deep256_campaign_overlap import TOOL_S, WARM_S, WRITER_S
import deep256_hard_controls as controls
from deep256_panel import need
import deep256_prefix_audit as audit
import deep256_prefix_repairs as prefix
import deep256_revision_budget as revision
from deep256_revision_panel import _binding, _check_binding
import deep256_shared_writer as writer

ORDER = ('S1', 'S2')
DOMAINS = ('dispatch', 'settlement', 'regression')
_FIRSTS = ('full', 'short')
_NEXT = {'full': 'eager_retry', 'short': 'fresh_full', 'fresh_full': 'fresh_retry'}
_ROUTES = dict(full='full', short='short', eager_retry='revise_full', fresh_full='full',
               fresh_retry='revise_full')
_REGRESSION_REASONS = revision._REASONS | {'Expected a short replacement function.', 'Expected valid UTF-8.'}


def _reasons(domain):
    return _REGRESSION_REASONS if domain == 'regression' else revision._REASONS


def _regression(name):
    need(type(name) is str, 'invalid historical regression task')
    task = next((task for task in c.tasks()[:16] if task.name == name), None)
    need(task is not None, 'invalid historical regression task')
    return task


def body(domain, name, role, previous=None, reason=None):
    """Render a cold request; only a retry of a full writer accepts public feedback."""
    need(type(domain) is str and domain in DOMAINS and type(name) is str and
         type(role) is str and role in _ROUTES, 'invalid hard panel request')
    route = _ROUTES[role]
    if domain != 'regression':
        group = controls.suites()[domain]
        task = next((rec.primary.task for rec in group if rec.primary.task.name == name), None)
        need(task is not None, 'task outside hard panel domain')
        return revision.body(group, task, route, previous, reason)

    task = _regression(name)
    if route == 'revise_full':
        need(revision._content(previous) and type(reason) is str and reason in _reasons(domain),
             'invalid historical public feedback')
        prompt = writer._whole(task, previous, reason, lambda _role, text, _cap: text, c.CAP)
    else:
        need(previous is None and reason is None, 'unexpected historical feedback')
        prompt = task.prompt
    req = c.off(prompt)
    if route != 'short':
        req['messages'] = [*prefix._history(c.tasks()[:16]), c.p._user(prompt)]
    return req


def manifest(fixtures, regression: str) -> dict:
    """Freeze pristine request identities and the parent-selected historical task."""
    task = _regression(regression)
    groups = controls.suites()
    names = {domain: [rec.primary.task.name for rec in groups[domain]] for domain in DOMAINS[:-1]}
    names['regression'] = [task.name]
    return {domain: [dict(name=name, short=_binding(fixtures, body(domain, name, 'short')),
                          full=_binding(fixtures, body(domain, name, 'full'))) for name in names[domain]]
            for domain in DOMAINS}


def schedule(label, bindings):
    """Validate the frozen roster, then mirror domains, task order, and first writers."""
    need(label in ORDER and type(bindings) is dict and bindings.keys() == set(DOMAINS),
         'invalid hard panel label or domain keys')
    groups = controls.suites()
    seen = {'warm', 'tool'}
    for domain in DOMAINS:
        entries = bindings[domain]
        need(type(entries) is list and len(entries) == (1 if domain == 'regression' else 6),
             'invalid hard panel domain size')
        for entry in entries:
            need(type(entry) is dict and entry.keys() == {'name', 'short', 'full'} and
                 type(entry['name']) is str and entry['name'] not in seen, 'invalid hard panel task identity')
            seen.add(entry['name'])
            for role in _FIRSTS:
                _check_binding(entry[role])
        if domain == 'regression':
            _regression(entries[0]['name'])
        else:
            need([entry['name'] for entry in entries] == [rec.primary.task.name for rec in groups[domain]],
                 'hard panel task order changed')
    reverse = label == 'S2'
    domains = DOMAINS[::-1] if reverse else DOMAINS
    firsts = _FIRSTS[::-1] if reverse else _FIRSTS
    return ((domain, entry['name'], role) for domain in domains
            for entry in (reversed(bindings[domain]) if reverse else bindings[domain]) for role in firsts)


def rows(saved):
    return saved['rows']


def _fallback(row, text):
    if row['primary'] or (role := _NEXT.get(row['role'])) is None:
        return None
    if role == 'fresh_full':
        return role, {}
    return role, dict(previous=text, reason=row['reason'], prior=row['answer'])


def measure(chat, budget, emit, slots, abort, *, fixtures, bindings, label, cases):
    import deep256_public_probes as public_probes

    steps = schedule(label, bindings)
    groups = controls.suites()
    records = {rec.primary.task.name: rec for domain in DOMAINS[:-1] for rec in groups[domain]}
    regression = _regression(bindings['regression'][0]['name'])
    regression_checks = c.checks(regression)
    frozen = {entry['name']: entry for domain in DOMAINS for entry in bindings[domain]}
    probes = public_probes.suites()
    need(probes.keys() == records.keys() and all(probes[name].task == rec.primary.task
         for name, rec in records.items()), 'public probe roster drift')
    send = partial(mtp._send, chat, budget, emit, fixtures)
    observed = []

    def add(row):
        emit(row)
        observed.append(row)

    def graded(domain, name, role, *, previous=None, reason=None, prior=None):
        sent = now()
        req = body(domain, name, role, previous, reason)
        binding = (_binding(fixtures, req) if prior is not None else
                   frozen[name]['short' if role == 'short' else 'full'])
        record = records.get(name)
        probe_fixture = probes[name] if record is not None and role in _FIRSTS else None
        checks = 2 if record is not None else regression_checks
        required = checks * c.CHECK_SECONDS
        probe_time = c.CHECK_SECONDS if probe_fixture is not None else 0
        reserve = required + probe_time
        row, text = send(name, req, binding, WRITER_S, reserve)
        need(budget() > reserve, 'late hard panel grader admission')
        grading = now()
        if record is None:
            primary = c.grade(regression, text)
            holdout = primary['holdout']
        else:
            primary = audit.check(record.primary, text)
            need(budget() > c.CHECK_SECONDS + probe_time, 'late hard panel independent grader admission')
            holdout = audit.check(record.holdout, text)['ok']
        done = now()
        ok, why = primary['ok'], primary['reason']
        need(done-grading <= required, 'hard panel grading exceeded reserve')
        need(type(ok) is bool and type(why) is str and (why == '' if ok else why in _reasons(domain)) and
             (type(holdout) is bool if checks == 2 else holdout is None),
             'invalid hard panel verdict')
        probe = None
        if probe_fixture is not None:
            need(budget() > probe_time, 'late public probe admission')
            probing = now()
            probe = audit.check(probe_fixture, text)['ok']
            need(type(probe) is bool and now()-probing <= probe_time, 'invalid or late public probe verdict')
        budget()
        row.update(domain=domain, role=role, prior=prior, reason=why, primary=ok,
                   holdout=holdout, verified=ok and holdout is not False, verdict_s=done-sent, probe=probe)
        add(row)
        return row, text

    add(send('warm', c.off('Reply with exactly OK.', 32), cases[0], WARM_S)[0])
    start = now()
    for domain, name, first_role in steps:
        row, text = graded(domain, name, first_role)
        while (next_step := _fallback(row, text)) is not None:
            role, feedback = next_step
            row, text = graded(domain, name, role, **feedback)
            del feedback
        del text
    wall_s = now()-start
    add(send('tool', c.tool_body(), cases[23], TOOL_S)[0])
    return dict(label=label, rows=observed, wall_s=wall_s)
