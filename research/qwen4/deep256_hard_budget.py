"""Cold-input accounting for fixed-payload retries, not model quality or latency."""
from pathlib import Path
import importlib
import re

import deep256_campaign as campaign
import deep256_panel as p
import deep256_repairs as repairs
import deep256_revision_budget as revision


def _summarize(first, full, retry):
    """Enumerate short, fresh-full, and optional full-feedback paths per task.

    Fixed payload controls apply only to the feedback call. The separate bound
    relaxes the dependency between a fresh-full call and its feedback call.
    """
    p.need(len(first) == len(full) == len(retry) == 6 and
           all(type(n) is int and n > 0 for n in (*first, *full)) and
           all(len(pair) == 2 and all(type(n) is int and n > 0 for n in pair)
               for pair in retry), 'invalid budget dimensions')
    # Each entry is (number of assignments, maximum extra-call charge).
    states = {0: (1, 0)}
    for fresh, (a, b) in zip(full, retry):
        choices = ((0, 0), (1, fresh), (2, fresh + a), (2, fresh + b))
        next_states = {}
        for count, (ways, cost) in states.items():
            for extra, charge in choices:
                key = count + extra
                old_ways, old_max = next_states.get(key, (0, -1))
                next_states[key] = (old_ways + ways, max(old_max, cost + charge))
        states = next_states
    initial, eager = sum(first), sum(full)
    # Relax the prerequisite: each fresh and maximal feedback charge may be
    # selected independently, regardless of task or call order.
    dimensions = sorted((charge for fresh, pair in zip(full, retry)
                         for charge in (fresh, max(pair))), reverse=True)
    rows = []
    for extra in range(13):
        ways, cost = states[extra]
        exact = initial + cost
        bound = initial + sum(dimensions[:extra])
        rows.append(dict(extra_calls=extra, assignments=ways,
                         max_fixed_payload_charge=exact,
                         dependency_relaxed_upper_charge=bound,
                         min_savings_eager_first=1 - exact / eager,
                         dependency_relaxed_savings_eager_first=1 - bound / eager))
    return rows


def _domain(group, fixtures):
    p.need(isinstance(group, tuple) and len(group) == 6 and
           len({r.primary.task.name for r in group}) == 6, 'invalid hard roster')
    hashes, short, full, retry = [], [], [], []

    def measure(request):
        key, count = fixtures.measure(request)
        p.need(isinstance(key, str) and re.fullmatch(r'[0-9a-f]{64}', key) is not None and
               type(count) is int and count > 0 and count + campaign.CAP <= p.CONTEXT,
               'invalid rendered request')
        hashes.append(key)
        return count

    for record in group:
        task = record.primary.task
        short.append(measure(revision.body(group, task, 'short')))
        full.append(measure(revision.body(group, task, 'full')))
        payloads = (record.primary.broken, record.near_miss)
        p.need(all(isinstance(code, str) and code.strip() and '```' not in code
                   for code in payloads), 'invalid fixed payload')
        retry.append(tuple(measure(revision.body(group, task, 'revise_full',
            '```python\n' + code.rstrip() + '\n```', repairs.MISMATCH))
            for code in payloads))
    rows = _summarize(short, full, retry)
    return dict(render_sha256=p.digest(hashes), eager_first_charge=sum(full),
                short_first_charge=sum(short),
                fixed_retry_upper_per_task=[max(pair) for pair in retry],
                by_extra_calls=rows,
                screen=all(row['min_savings_eager_first'] >= .25 for row in rows[:4]))


def study(source: Path) -> dict:
    controls = importlib.import_module('deep256_hard_controls')
    manifest = controls.manifest(source)
    groups = controls.suites()
    p.need(tuple(groups) == ('dispatch', 'settlement'), 'hard domain order mismatch')
    fixtures = p.fixtures()
    domains = {name: _domain(group, fixtures) for name, group in groups.items()}
    return dict(**manifest, tokenizer_sha256=fixtures.digest, domains=domains,
                assumptions=('Cold short first request per task, optionally followed by a cold '
                             'fresh full request and then one cold full feedback retry using either '
                             'fixed prior-answer control. The upper bound relaxes the fresh-call '
                             'prerequisite for feedback. Eager comparator is one cold full request '
                             'per task and no retries. Output tokens and model quality excluded.'),
                screen=all(domain['screen'] for domain in domains.values()))
