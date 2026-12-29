"""Collect mirrored cold stock writers and primary-triggered revisions."""
from functools import partial
import re
from time import monotonic as now

import deep256_campaign as c
import deep256_campaign_mtp as mtp
from deep256_campaign_overlap import TOOL_S, WARM_S, WRITER_S
from deep256_panel import digest, need
import deep256_prefix_audit as audit
import deep256_repair_power as power
import deep256_revision_budget as revision

ORDER = ('S1', 'S2')
_DOMAINS = ('fulfillment', 'metering')
_SHORT_FALLBACKS = ('fresh_full', 'feedback_full', 'feedback_short')
_BODY_ROUTES = dict(full='full', short='short', fresh_full='full', eager_retry='revise_full',
                    feedback_full='revise_full', feedback_short='revise_short')
_SHA = re.compile(r'[0-9a-f]{64}')


def _check_binding(binding):
    need(type(binding) is dict and binding.keys() == {'request', 'render', 'n', 'cap'} and
         all(type(binding[k]) is str and _SHA.fullmatch(binding[k]) for k in ('request', 'render')) and
         type(binding['n']) is int and 0 < binding['n'] <= c.Profile.SOLO.context - c.CAP and
         type(binding['cap']) is int and binding['cap'] == c.CAP, 'invalid revision request binding')


def _binding(fixtures, body):
    render, n = fixtures.measure(body)
    binding = dict(request=digest(body), render=render, n=n, cap=body['max_tokens'])
    _check_binding(binding)
    return binding


def manifest(fixtures):
    """Freeze only the ordered pristine short and full request identities."""
    result = {}
    for domain, group in power.suites().items():
        entries = []
        for record in group:
            task = record.primary.task
            entries.append(dict(name=task.name, short=_binding(fixtures, revision.body(group, task, 'short')),
                                full=_binding(fixtures, revision.body(group, task, 'full'))))
        result[domain] = entries
    return result


def schedule(label, bindings):
    """Yield each first writer and its conditional fallback roles in physical order."""
    need(label in ORDER and type(bindings) is dict and tuple(bindings) == _DOMAINS,
         'invalid revision label or domain order')
    names = {'warm', 'tool'}
    for entries in bindings.values():
        need(type(entries) is list and len(entries) == 6, 'invalid revision domain size')
        for entry in entries:
            need(type(entry) is dict and entry.keys() == {'name', 'short', 'full'} and
                 type(entry['name']) is str and entry['name'] and entry['name'] not in names,
                 'invalid revision task identity')
            names.add(entry['name'])
            _check_binding(entry['short'])
            _check_binding(entry['full'])
    if label == 'S1':
        firsts = (('full', ('eager_retry',)), ('short', _SHORT_FALLBACKS))
        domains = bindings.items()
    else:
        firsts = (('short', _SHORT_FALLBACKS[::-1]), ('full', ('eager_retry',)))
        domains = ((domain, reversed(bindings[domain])) for domain in reversed(bindings))
    return ((domain, entry['name'], role, fallbacks)
            for domain, entries in domains for entry in entries for role, fallbacks in firsts)


def rows(saved):
    return saved['rows']


def measure(chat, budget, emit, slots, abort, *, fixtures, bindings, label, cases):
    steps = schedule(label, bindings)
    jobs = {}
    for domain, group in power.suites().items():
        for record, frozen in zip(group, bindings[domain], strict=True):
            name = record.primary.task.name
            need(name == frozen['name'], 'revision task order changed')
            jobs[name] = group, record, frozen

    send = partial(mtp._send, chat, budget, emit, fixtures)
    reserve = 2*c.CHECK_SECONDS
    observed = []

    def add(row):
        emit(row)
        observed.append(row)

    def graded(domain, name, role, *, previous=None, reason=None, prior=None):
        sent = now()
        group, record, frozen = jobs[name]
        body = revision.body(group, record.primary.task, _BODY_ROUTES[role], previous, reason)
        binding = (_binding(fixtures, body) if prior is not None else frozen['short' if role == 'short' else 'full'])
        row, text = send(name, body, binding, WRITER_S, reserve)
        need(budget() > reserve, 'late grader admission')
        grading = now()
        primary = audit.check(record.primary, text)
        need(budget() > c.CHECK_SECONDS, 'late independent grader admission')
        holdout = audit.check(record.holdout, text)['ok']
        done = now()
        need(done-grading <= reserve, 'grading exceeded reserve')
        budget()
        ok, why = primary['ok'], primary['reason']
        need(type(ok) is bool and type(holdout) is bool and type(why) is str and
             (why == '' if ok else why in revision._REASONS), 'invalid revision verdict')
        row.update(domain=domain, role=role, prior=prior, reason=why, primary=ok,
                   holdout=holdout, verified=ok and holdout, verdict_s=done-sent)
        add(row)
        return row, text

    add(send('warm', c.off('Reply with exactly OK.', 32), cases[0], WARM_S)[0])
    start = now()
    for domain, name, first_role, fallbacks in steps:
        first, previous = graded(domain, name, first_role)
        if not first['primary']:
            for role in fallbacks:
                if role == 'fresh_full':
                    graded(domain, name, role)
                else:
                    graded(domain, name, role, previous=previous, reason=first['reason'], prior=first['answer'])
        del previous
    wall_s = now()-start
    add(send('tool', c.tool_body(), cases[23], TOOL_S)[0])
    return dict(label=label, rows=observed, wall_s=wall_s)
