"""Cold-input budget for the frozen six-task revision panel; not a quality claim."""
from itertools import combinations, product
from math import comb
from pathlib import Path
import importlib
import re

import deep256_campaign as campaign
import deep256_panel as p
import deep256_prefix_repairs as prefix
import deep256_repairs as repairs
import deep256_shared_writer as writer

ROUTES = ('full', 'short', 'revise_full', 'revise_short')
POLICIES = {
    'eager_retry': ('full', 'revise_full'),
    'fresh_full': ('short', 'full'),
    'feedback_full': ('short', 'revise_full'),
    'feedback_short': ('short', 'revise_short'),
}
# Chat-template delimiters and internal reasoning/tool markup are not ordinary code fences.
_MARKER = re.compile(r'<\|[^\n]*?\|>|</?(?:think|tool_call|tool_response)\b[^>]*>', re.I)
_REASONS = frozenset((repairs.MISMATCH, *repairs.FAILURES.values(),
                      'Return just one python fenced code block.'))


def _content(value):
    return isinstance(value, str) and bool(value.strip()) and not _MARKER.search(value)


def body(group, task, route, previous=None, reason=None):
    """Build one cold request. Caller binds a retry to this task's own first answer."""
    p.need(isinstance(group, tuple) and len(group) == 6 and
           sum(record.primary.task is task for record in group) == 1, 'invalid task group')
    p.need(route in ROUTES and _content(task.prompt), 'invalid route or task')
    revision = route.startswith('revise_')
    if revision:
        p.need(_content(previous) and _content(reason) and reason in _REASONS, 'invalid public feedback')
        prompt = writer._whole(task, previous, reason, lambda _role, text, _cap: text, campaign.CAP)
    else:
        p.need(previous is None and reason is None, 'unexpected feedback')
        prompt = task.prompt
    req = campaign.off(prompt, campaign.CAP)
    if route in ('full', 'revise_full'):
        tasks = [record.primary.task for record in group]
        p.need(all(_content(t.prompt) and _content(t.name) for t in tasks), 'invalid task history')
        req['messages'] = [*prefix._history(tasks), p._user(prompt)]
    return req


def _summarize(first, fallback, eager_first, eager_retry):
    """Worst cases per cardinality over every subset and both fixed payload controls."""
    result = []
    initial, eager = sum(first), sum(eager_first)
    for size in range(7):
        max_charge, min_retry_savings = 0, float('inf')
        for subset in combinations(range(6), size):
            for variants in product(range(2), repeat=size):
                charge = initial + sum(fallback[i][v] for i, v in zip(subset, variants))
                reference = eager + sum(eager_retry[i][v] for i, v in zip(subset, variants))
                max_charge = max(max_charge, charge)
                min_retry_savings = min(min_retry_savings, 1 - charge / reference)
        result.append(dict(escalations=size, subsets=comb(6, size),
                           max_charge=max_charge, min_savings_eager_first=1 - max_charge / eager,
                           min_savings_eager_retry=min_retry_savings))
    return result


def _domain(group, fixtures):
    p.need(isinstance(group, tuple) and len(group) == 6 and
           len({r.primary.task.name for r in group}) == 6, 'invalid fresh roster')
    first = {route: [] for route in ('short', 'full')}
    retry = {route: [] for route in ('revise_full', 'revise_short')}
    hashes = []

    def measure(request):
        key, count = fixtures.measure(request)
        p.need(isinstance(key, str) and re.fullmatch(r'[0-9a-f]{64}', key) is not None and
               type(count) is int and count > 0 and count + campaign.CAP <= p.CONTEXT,
               'invalid rendered request')
        hashes.append(key)
        return count

    for record in group:
        task = record.primary.task
        for route in first:
            first[route].append(measure(body(group, task, route)))
        payloads = (record.primary.broken, record.near_miss)
        p.need(all(isinstance(code, str) and code.strip() and '```' not in code for code in payloads),
               'invalid fixed payload')
        for route in retry:
            retry[route].append(tuple(measure(body(group, task, route,
                '```python\n' + code.rstrip() + '\n```', repairs.MISMATCH)) for code in payloads))
    fallback = dict(retry, full=[(n, n) for n in first['full']])
    metrics = {name: _summarize(first[start], fallback[end], first['full'], retry['revise_full'])
               for name, (start, end) in POLICIES.items()}
    qualifying = [row['escalations'] for row in metrics['feedback_full']
                  if row['min_savings_eager_first'] >= .25]
    return dict(render_sha256=p.digest(hashes), routes=metrics,
                guaranteed_escalations=max(qualifying, default=None))


def study(source: Path) -> dict:
    power = importlib.import_module('deep256_repair_power')
    manifest = power.manifest(source)
    groups = power.suites()
    p.need(tuple(groups) == ('fulfillment', 'metering'), 'fresh domain order mismatch')
    fixtures = p.fixtures()
    domains = {domain: _domain(groups[domain], fixtures) for domain in groups}
    return dict(**manifest, tokenizer_sha256=fixtures.digest, domains=domains,
                screen=all(value['guaranteed_escalations'] is not None and
                           value['guaranteed_escalations'] >= 3 for value in domains.values()))
