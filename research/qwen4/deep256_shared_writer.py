"""One writer per task. Retry strategies share failures, never each other's answers."""
from functools import partial
from time import monotonic

import deep256_local_edit as edit
import deep256_panel as p
import deep256_prefix_audit as audit
import deep256_prefix_gate as gate
import deep256_prefix_repairs as workload
import deep256_repairs as repairs
import deep256_retry as retry

ORDER = ('D1', 'E1', 'E2', 'D2')
EXAMPLE_ORDER = ('D1', 'X1', 'X2', 'D2')


def _whole(task, previous, reason, request, cap):
    # Match the sealed productivity.repair prompt without asking for another writer.
    prompt = (task.prompt + '\nPrevious submission (untrusted):\n' + previous + '\nCheck failed: ' + reason +
              '\nFix the failure. Return only the corrected function in one python fenced block.')
    return request('retry', prompt, cap)


def _run(chat, fixtures, tasks, grade, hidden, *, examples=None):
    request = workload.requests(chat, fixtures, tasks, pin=True)

    def checked(task, text, call, start):
        verdict = grade(task, text)
        probe = audit.check(hidden[task.name], text)['ok'] if task.name in hidden else None
        return dict(name=task.name, call=call, check=verdict, hidden=probe, graded=p.digest(text),
                    seconds=monotonic()-start)

    writers, failed, sweeps = [], [], []
    started = monotonic()
    for task in tasks:
        start = monotonic()
        text, call = request('writer', task.prompt, workload._CAP)
        row = checked(task, text, call, start)
        writers.append(row)
        if not row['check']['ok']:
            failed.append((task, text, row['check']['reason'], call['answer']))
    writer_s = monotonic()-started
    for label in (ORDER if examples is None else EXAMPLE_ORDER):
        attempt = edit.retry_edit if label.startswith('E') else _whole
        rows = []
        begin = monotonic()
        for task, previous, reason, parent in failed:
            start = monotonic()
            if label.startswith('X') and task.name in examples:
                reason += '\n' + examples[task.name]
            text, call = attempt(task, previous, reason, request, workload._CAP)
            row = checked(task, text, call, start)
            row['parent'] = parent
            rows.append(row)
        sweeps.append(dict(label=label, rows=rows, seconds=monotonic()-begin))
    summary = dict(seconds=monotonic()-started, writer_s=writer_s, first_pass=len(tasks)-len(failed))
    return dict(writers=writers, sweeps=sweeps, summary=summary)


def measure(chat, fixtures, *, examples=None, transfer_hidden=None):
    hidden, extra = audit.suites()
    original = _run(chat, fixtures, repairs.tasks(expanded=True), partial(repairs.grade, expanded=True),
                    hidden, examples=examples)
    transfer = _run(chat, fixtures, [f.task for f in extra.values()],
                    lambda task, text: audit.check(extra[task.name], text), transfer_hidden or {}, examples=examples)
    return dict(repairs=original, transfer=transfer)


def _validate(row, hidden, reasons):
    call, check = row['call'], row['check']
    p.need(gate._positive(row['seconds']) and gate._hash(call['answer']) and gate._hash(call['prompt'])
           and row['graded'] == call.get('submission', call['answer']) and type(check['ok']) is bool
           and (type(row['hidden']) is bool if row['name'] in hidden else row['hidden'] is None),
           'invalid attempt or unbound grade')
    if check['ok'] and row['hidden'] is False:
        reasons.append('accepted answer failed holdout: ' + row['name'])


def _view(writers, writer_s, sweep, hidden, reasons):
    """Charge one writer and at most one retry, even though we measured four policies in sequence."""
    retries = sweep['rows']
    p.need([r['name'] for r in retries] == [w['name'] for w in writers if not w['check']['ok']]
           and sweep['seconds'] >= sum(r['seconds'] for r in retries), 'missing or unexpected retry')
    pending = iter(retries)
    rows, solved = [], set()
    for writer in writers:
        attempts = [writer]
        if not writer['check']['ok']:
            attempt = next(pending)
            _validate(attempt, hidden, reasons)
            p.need(attempt['parent'] == writer['call']['answer'], 'changed retry parent')
            attempts.append(attempt)
        last = attempts[-1]
        if last['check']['ok'] and last['hidden'] is not False:
            solved.add(writer['name'])
        rows.append(dict(name=writer['name'], calls=[a['call'] for a in attempts],
                         checks=[a['check'] for a in attempts], seconds=sum(a['seconds'] for a in attempts)))
    return dict(rows=rows, signature=workload._signature(rows), summary=dict(seconds=writer_s+sweep['seconds'])), solved


def compare(panel, names, hidden, *, examples=None):
    writers, sweeps, summary = panel['writers'], panel['sweeps'], panel['summary']
    order = ORDER if examples is None else EXAMPLE_ORDER
    p.need([w['name'] for w in writers] == names and len(set(names)) == len(names)
           and tuple(s['label'] for s in sweeps) == order, 'incomplete writer or sweep order')
    p.need(summary['writer_s'] >= sum(w['seconds'] for w in writers)
           and summary['seconds'] >= summary['writer_s'] + sum(s['seconds'] for s in sweeps)
           and summary['first_pass'] == sum(w['check']['ok'] for w in writers), 'inconsistent writer summary')
    reasons = []
    for writer in writers:
        _validate(writer, hidden, reasons)
    panels, solves = zip(*(_view(writers, summary['writer_s'], s, hidden, reasons) for s in sweeps))
    if not sweeps[0]['rows']:
        reasons.append('no failed writers')
    for group in zip(*(s['rows'] for s in sweeps), strict=True):
        calls = [r['call'] for r in group]
        if len({c['cached'] for c in calls}) != 1 or not calls[0]['cached']:
            reasons.append('retry cache mismatch: ' + group[0]['name'])
        for a, b in ((0, 3), (1, 2)):
            p.need(all(calls[a][k] == calls[b][k] for k in ('prompt', 'n', 'cap')), 'retry input drift')
        name = group[0]['name']
        targeted = examples is None or name in examples
        p.need((calls[0]['prompt'] != calls[1]['prompt']) == targeted, 'wrong retry intervention: ' + name)
        if not targeted and len({c['answer'] for c in calls}) != 1:
            reasons.append('negative control drift: ' + name)
    if retry._signature(panels[1]['rows'], False) != retry._signature(panels[2]['rows'], False) or solves[1] != solves[2]:
        reasons.append('edit signature drift' if examples is None else 'example signature drift')
    comparisons = []
    for i in (1, 2):
        comparisons.append(edit._panel([panels[0], panels[i], panels[3]], names,
                                       [solves[0], solves[i], solves[3]], reasons, localized=examples is None))
    return dict(reasons=list(dict.fromkeys(reasons)), comparisons=comparisons,
                seconds=[v['summary']['seconds'] for v in panels], solved=list(map(len, solves)))


def decide(arms, names, *, examples=None, transfer_hidden=None):
    reasons = edit.probe_failures(arms)
    metrics = {}
    for key, arm in zip(audit.RECEIPTS, arms, strict=True):
        metrics[key] = {}
        for repo, hidden in [('repairs', audit.hidden.CASES), ('transfer', transfer_hidden or {})]:
            result = compare(arm[repo], names[repo], hidden, examples=examples)
            metrics[key][repo] = result
            reasons.extend(f'{key} {repo}: {reason}' for reason in result['reasons'])
        for i, label in enumerate((ORDER if examples is None else EXAMPLE_ORDER)[1:3]):
            gains = {name for repo in metrics[key].values() for name in repo['comparisons'][i]['gained']}
            if not gains or (examples is not None and gains.isdisjoint(examples)):
                reasons.append(f'{key} {label}: no new verified repair')
    return dict(passed=not reasons, screening_only=True, reasons=reasons, metrics=metrics)
