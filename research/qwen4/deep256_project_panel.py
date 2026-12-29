"""Collect mirrored cold project writers with independent verdicts and own-route feedback."""
from functools import partial
from time import monotonic as now

import deep256_campaign as campaign
import deep256_campaign_hard as historical
import deep256_campaign_mtp as mtp
from deep256_campaign_overlap import TOOL_S, WARM_S, WRITER_S
import deep256_hard_panel as hard
from deep256_panel import need
import deep256_prefix_audit as audit
import deep256_project_controls as controls
import deep256_project_costs as costs
from deep256_revision_panel import _binding, _check_binding

ORDER = ('S1', 'S2')
DOMAINS = ('library', 'telemetry', 'regression')
_FIRSTS = ('full', 'selected', 'local')
_RETRIES = {'full': 'full_retry', 'selected': 'selected_retry'}


def body(domain, name, role, previous=None, reason=None):
    """Render a pristine writer or one public revision of its own answer."""
    need(type(domain) is str and domain in DOMAINS and type(name) is str and type(role) is str,
         'invalid project writer')
    retry = role in _RETRIES.values()
    base = role.removesuffix('_retry') if retry else role
    need(base in _FIRSTS and (not retry or (previous is not None and reason is not None)) and
         (retry or (previous is None and reason is None)), 'invalid project writer feedback')
    if domain == 'regression':
        need(name == historical.regression() and base == 'full', 'invalid project sentinel writer')
        return hard.body(domain, name, 'eager_retry' if retry else 'full', previous, reason)
    return costs.body(domain, name, base, previous, reason)


def manifest(fixtures):
    """Freeze pristine project renderings and the historical full-context sentinel."""
    name = historical.regression()
    return {**costs.manifest(fixtures),
            'regression': [dict(name=name, full=_binding(fixtures, body('regression', name, 'full')))]}


def schedule(label, bindings):
    """Validate the frozen roster and enumerate physical pristine calls in mirrored order."""
    need(label in ORDER and type(bindings) is dict and bindings.keys() == set(DOMAINS),
         'invalid project start or domain keys')
    groups = controls.suites()
    seen = {'warm', 'tool'}
    for domain in DOMAINS:
        sentinel = domain == 'regression'
        expected = ([historical.regression()] if sentinel else
                    [record.primary.task.name for record in groups[domain]])
        roles = ('full',) if sentinel else _FIRSTS
        entries = bindings[domain]
        need(type(entries) is list and len(entries) == len(expected) == (1 if sentinel else 6),
             'invalid project roster size')
        for entry, name in zip(entries, expected, strict=True):
            need(type(entry) is dict and entry.keys() == {'name', *roles} and
                 type(entry['name']) is str and entry['name'] == name and name not in seen,
                 'invalid project task identity or order')
            seen.add(name)
            for role in roles:
                _check_binding(entry[role])
            if not sentinel and entry['selected']['request'] == entry['local']['request']:
                need(entry['selected'] == entry['local'], 'inconsistent shared project rendering')

    reverse = label == 'S2'
    domains = DOMAINS[::-1] if reverse else DOMAINS
    roles = _FIRSTS[::-1] if reverse else _FIRSTS
    return ((domain, entry['name'], role) for domain in domains
            for entry in (reversed(bindings[domain]) if reverse else bindings[domain])
            for role in (('full',) if domain == 'regression' else roles)
            if role != 'local' or entry['selected']['request'] != entry['local']['request'])


def rows(saved):
    return saved['rows']


def _retry(role, primary):
    return _RETRIES.get(role) if primary is False else None


def measure(chat, budget, emit, slots, abort, *, fixtures, bindings, label, cases):
    steps = schedule(label, bindings)
    groups = controls.suites()
    records = {record.primary.task.name: record for domain in DOMAINS[:-1] for record in groups[domain]}
    sentinel = hard._regression(bindings['regression'][0]['name'])
    sentinel_checks = campaign.checks(sentinel)
    frozen = {entry['name']: entry for domain in DOMAINS for entry in bindings[domain]}
    send = partial(mtp._send, chat, budget, emit, fixtures)
    observed = []

    def add(row):
        emit(row)
        observed.append(row)

    def graded(domain, name, role, *, previous=None, reason=None, prior=None):
        sent = now()
        req = body(domain, name, role, previous, reason)
        binding = frozen[name][role] if prior is None else _binding(fixtures, req)
        checks = sentinel_checks if domain == 'regression' else 2
        reserve = checks * campaign.CHECK_SECONDS
        row, text = send(name, req, binding, WRITER_S, reserve)
        need(budget() > reserve, 'late project grader admission')
        grading = now()
        if domain == 'regression':
            primary = campaign.grade(sentinel, text)
            holdout = primary['holdout']
        else:
            record = records[name]
            primary = audit.check(record.primary, text)
            need(budget() > campaign.CHECK_SECONDS, 'late project independent grader admission')
            holdout = audit.check(record.holdout, text)['ok']
        done = now()
        ok, why = primary['ok'], primary['reason']
        need(done - grading <= reserve and budget() > 0, 'project grading exceeded reserve')
        need(type(ok) is bool and type(why) is str and (why == '' if ok else why in hard._reasons(domain)) and
             (type(holdout) is bool if checks == 2 else holdout is None), 'invalid project verdict')
        row.update(domain=domain, role=role, prior=prior, reason=why, primary=ok,
                   holdout=holdout, verified=ok and holdout is not False, verdict_s=done - sent)
        add(row)
        return row, text

    add(send('warm', campaign.off('Reply with exactly OK.', 32), cases[0], WARM_S)[0])
    start = now()
    for domain, name, role in steps:
        first, text = graded(domain, name, role)
        if (retry := _retry(role, first['primary'])) is not None:
            graded(domain, name, retry, previous=text, reason=first['reason'], prior=first['answer'])
        del text
    wall_s = now() - start
    add(send('tool', campaign.tool_body(), cases[23], TOOL_S)[0])
    return dict(label=label, rows=observed, wall_s=wall_s)
