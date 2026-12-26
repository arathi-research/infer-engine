"""Frozen same-snapshot prefix isolation screen; no serving configuration changes."""
import random
from statistics import median
import sys
from types import SimpleNamespace

import deep256_campaign as c
import deep256_panel as p
import deep256_prefix_gate as gate
import deep256_prefix_tail as tail

ORDER = ('seed', *(f'{kind}-{i}' for i in range(1, 7)
                    for kind in ('private-a', 'private-b', 'sibling', 'resume-a', 'resume-b')),
         'edit-head', 'edit-tail', 'opt-out')
SIBLINGS = tuple(f'sibling-{i}' for i in range(1, 7))


def _body(system, question, *, cache=True):
    return p._body([p.message('system', system), p._user(question)], 64,
                   checkpoint=cache, reuse=cache)


def _ids(fixtures, body):
    return fixtures.tok.encode(fixtures.render(body), parse_special=True)


def _lcp(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def _resume_bound(fixtures, body, ids):
    # Only the prior user and validated assistant turns can be resident,
    # never the new follow-up. Account for merges at the end of the turn.
    messages, tools, kwargs = fixtures.frontend.openai_to_messages(body)
    kwargs['add_generation_prompt'] = False
    history = fixtures.template.render(messages[:-1], tools=tools, **kwargs)
    return _lcp(ids, fixtures.tok.encode(history, parse_special=True))


def _pin_tokens(fixtures, body, ids):
    # Invoke the installed server's actual resolver, including its rendering and
    # tokenizer boundary/merge rules. Only plain Qwen text is in this fixture.
    paths = sys.path[:]
    try:
        server = p._local('serve.server', p.TERMINAL)
    finally:
        sys.path[:] = paths
    messages, tools, kwargs = fixtures.frontend.openai_to_messages(body)
    service = SimpleNamespace(template=fixtures.template, tok=fixtures.tok,
                              literals=server.literal_tags(getattr(fixtures.tok, 'control_tokens', ())),
                              effort_end=False, inkling=False, PREFIX_END=server.Service.PREFIX_END)
    result = server.Service.resolve_prefix(service, body['strata_prefix'], messages, tools, kwargs, ids)
    p.need(set(result) == {'tokens'} and type(result['tokens']) is int and result['tokens'] > 0,
           'unresolved prefix')
    return result['tokens']


def design(fixtures):
    first, last = p._salt('mixed-prefix:head'), p._salt('mixed-prefix:tail')
    head2, tail2 = p._salt('mixed-prefix:head-edit'), p._salt('mixed-prefix:tail-edit')
    salts = [first, last, head2, tail2, p._salt('mixed-prefix:opt-out')]
    salts += [p._salt(f'mixed-prefix:{i}:{side}') for i in range(1, 7)
              for side in ('a', 'b', 'sibling')]
    p.need(len(set(salts)) == len(salts), 'duplicate fixture salt')
    header = 'Frozen repository snapshot.\n'
    archive = fixtures.bundle(33792, header, [(.4, f'\nHead key: {first}\n')],
                              f'\nTail key: {last}\nEnd of snapshot.')
    p.need(archive.count(first) == archive.count(last) == 1 and
           archive.index(first) < len(archive)-512 <= archive.index(last), 'invalid edit positions')
    question = 'Return the head key and tail key, separated by one space, and nothing else.'
    expected = first+' '+last
    cases = [('seed', _body(archive, question), expected)]
    for i in range(1, 7):
        keys = [p._salt(f'mixed-prefix:{i}:{side}') for side in ('a', 'b')]
        histories = []
        for side, key in zip(('a', 'b'), keys):
            body = _body(archive, f'Private key: {key}. Return only this private key.')
            cases.append((f'private-{side}-{i}', body, key))
            histories.append(body['messages'])
        sibling_key = p._salt(f'mixed-prefix:{i}:sibling')
        sibling_question = (f'Request key: {sibling_key}. Return the request key, head key and tail key, '
                            'separated by single spaces, and nothing else.')
        cases.append((f'sibling-{i}', _body(archive, sibling_question), sibling_key+' '+expected))
        for side, key, messages in zip(('a', 'b'), keys, histories):
            body = p._body([*messages, p.message('assistant', key),
                            p._user('Repeat only my private key.')], 64, checkpoint=True, reuse=True)
            cases.append((f'resume-{side}-{i}', body, key))
    cases += [('edit-head', _body(archive.replace(first, head2), question), head2+' '+last),
              ('edit-tail', _body(archive.replace(last, tail2), question), first+' '+tail2)]
    fresh = fixtures.bundle(33792, 'Fresh independent snapshot.\n',
                            [(.4, f'\nFresh key: {salts[4]}\n')], '\nEnd of snapshot.')
    cases.append(('opt-out', _body(fresh, 'Return only the fresh key.', cache=False), salts[4]))
    p.need(tuple(name for name, _, _ in cases) == ORDER, 'invalid isolation schedule')
    return cases


def _request(body, candidate, name):
    if candidate and (name == 'seed' or name in SIBLINGS):
        return tail.reserve_tail(dict(body, strata_prefix={'messages': 1}))
    return body


def manifest(fixtures):
    cases = design(fixtures)
    ids = [_ids(fixtures, body) for _, body, _ in cases]
    result = []
    for i, (name, body, expected) in enumerate(cases):
        render, n = fixtures.measure(body)
        p.need(n == len(ids[i]) and n + 64 <= p.CONTEXT, 'render mismatch')
        if name == 'seed':
            p.need(abs(n-33792) <= 128, 'snapshot target drift')
        pin_body = _request(body, True, name)
        pin = _pin_tokens(fixtures, pin_body, ids[i]) if 'strata_prefix' in pin_body else None
        if name.startswith('resume-'):
            max_reuse = _resume_bound(fixtures, body, ids[i])
            p.need(0 < max_reuse < n, 'invalid private history boundary')
        else:
            max_reuse = max((_lcp(ids[i], ids[j]) for j in range(i)), default=0)
        result.append(dict(name=name, render=render, n=n, answer=p.digest(expected),
                           request=p.digest(body), candidate_request=p.digest(pin_body),
                           pin=pin, max_reuse=max_reuse))
    return result


def prepare(run, track, fixtures):
    p.need(track == 'mixed-prefix', 'wrong track')
    cases = manifest(fixtures)
    bounds = {row['name']: row['max_reuse'] for row in cases}
    pin = cases[0]['pin']
    p.need(bounds['edit-head'] < pin <= bounds['edit-tail'] and
           all(row['pin'] == pin for row in cases if row['name'] in SIBLINGS), 'unusable pin boundary')
    # Epochs 28/43: 8.9 s cold, 4.8 s sibling, 0.127 s private resume TTFT.
    # Include startup, warm-up, release and settle, not just prompt work.
    limits = [10 if name in ('seed', 'edit-head', 'edit-tail', 'opt-out') else
              .5 if name.startswith('resume-') else 5.1 for name in ORDER]
    return dict(profile='SOLO', minimum_s=530, arm_s=170, case_s=limits, warm_s=3,
                order=['A1', 'B', 'A2'], task_ids=list(ORDER), mode='isolation-only',
                cases=cases, intervention='scoped-tail', target=33792, cap=64,
                primary='median_sibling_ttft_s', paired_draws=10000)


def measure(chat, budget, emit, fixtures, frozen, candidate, case_s, warm_s):
    cases = design(fixtures)
    p.need(len(case_s) == len(cases) and all(t > 0 for t in case_s) and warm_s > 0
           and budget() > warm_s + sum(case_s) + 10, 'insufficient isolation panel budget')
    reserve = sum(case_s) + 10

    def bounded(body):
        def remaining():
            left = budget()-reserve
            p.need(left > 0, 'isolation request consumed later case or drain reserve')
            return left
        return chat(body, check=remaining)

    c.warm(bounded, fixtures, emit)
    panel = p._Panel(bounded, fixtures)
    for index, ((name, base, expected), spec) in enumerate(zip(cases, frozen, strict=True)):
        p.need(budget() > reserve, 'insufficient isolation case budget')
        reserve -= case_s[index]
        body = _request(base, candidate, name)
        p.need(spec['name'] == name and spec['answer'] == p.digest(expected) and
               spec['candidate_request' if candidate else 'request'] == p.digest(body),
               'frozen isolation request drift')
        row = panel.measure(name, body, warm=None)
        p.need(c.validate(row, body, fixtures) == spec['render'] and row['prompt_tokens'] == spec['n']
               and row['cached_tokens'] <= spec['max_reuse'], 'native isolation evidence mismatch')
        # Exact identity makes the pre-rendered resume history the actual answer.
        correct = row['content'] == expected
        panel.score(correct)
        sample = panel.samples[-1]
        sample['pin_tokens'] = spec['pin'] if candidate else None
        sample['max_reuse'] = spec['max_reuse']
        # Only bounded, content-free receipts leave this function.
        receipt = {k: sample[k] for k in ('name', 'prompt_sha256', 'budget', 'prompt_tokens',
                    'completion_tokens', 'cached_tokens', 'ttft_s', 'wall_s', 'correct',
                    'pin_tokens', 'max_reuse')}
        receipt['fingerprint'] = panel.fingerprints[name]
        emit(receipt)
        p.need(correct, 'wrong isolation marker')
    return dict(samples=[{k: row[k] for k in ('name', 'prompt_sha256', 'budget', 'prompt_tokens',
                'completion_tokens', 'cached_tokens', 'ttft_s', 'wall_s', 'correct', 'pin_tokens',
                'max_reuse')} for row in panel.samples], fingerprints=panel.fingerprints,
                safety_ok=True, mode='isolation-only')


def decide(arms):
    reasons, metrics, batches = [], {}, []
    if not isinstance(arms, (list, tuple)) or len(arms) != 3:
        return dict(passed=False, eligible=False, reasons=['missing bracket'], metrics={})
    for arm in arms:
        try:
            p.need(isinstance(arm, dict) and arm.get('safety_ok') is True and
                   arm.get('mode') == 'isolation-only', 'invalid arm')
            samples = arm['samples']
            p.need(isinstance(samples, list) and tuple(r.get('name') for r in samples) == ORDER,
                   'incomplete or reordered workload')
            rows = {r['name']: r for r in samples}
            gate._validate(rows, arm['fingerprints'])
            for name, row in rows.items():
                p.need(type(row.get('max_reuse')) is int and 0 <= row['max_reuse'] <= row['prompt_tokens']
                       and row['cached_tokens'] <= row['max_reuse'], 'invalid cache boundary')
                if name in ('seed', 'opt-out'):
                    p.need(row['cached_tokens'] == 0, 'cold request reused cache')
            batches.append(rows)
        except (p.Invalid, KeyError, TypeError, AttributeError):
            reasons.append('invalid isolation evidence')
    if len(batches) == 3:
        seed_pin = batches[1]['seed'].get('pin_tokens')
        if (type(seed_pin) is not int or seed_pin <= 0 or
            not batches[1]['edit-head']['max_reuse'] < seed_pin <= batches[1]['edit-tail']['max_reuse'] or
            batches[1]['edit-tail']['max_reuse'] >= batches[1]['edit-tail']['prompt_tokens']):
            reasons.append('invalid edit boundaries')
        for name in ORDER:
            rows = [batch[name] for batch in batches]
            for field in ('prompt_sha256', 'prompt_tokens', 'completion_tokens', 'budget', 'max_reuse'):
                if len({r[field] for r in rows}) != 1:
                    reasons.append('unpaired request or output')
                    break
            if len({p.digest(arm['fingerprints'][name]) for arm in arms}) != 1:
                reasons.append('answer drift')
        for name in SIBLINGS:
            a, b, d = (batch[name] for batch in batches)
            pin = b.get('pin_tokens')
            if (type(pin) is not int or pin != seed_pin or pin <= 0 or pin > b['max_reuse'] or
                b['cached_tokens'] < pin or min(a['cached_tokens'], b['cached_tokens'], d['cached_tokens']) < 16384 or
                b['cached_tokens'] <= max(a['cached_tokens'], d['cached_tokens'])):
                reasons.append('insufficient resolved sibling reuse')
        for batch in (batches[0], batches[2]):
            if any(row.get('pin_tokens') is not None for row in batch.values()):
                reasons.append('control pin contamination')
        if any(batches[1][name].get('pin_tokens') is not None for name in ORDER
               if name != 'seed' and name not in SIBLINGS):
            reasons.append('private pin contamination')
        # The historical gates operate on a sibling-only view. Keep their
        # legacy names local to this projection, not the 34-call fixture.
        projected = [{'prefix-'+name: batch[name] for name in ('seed', *SIBLINGS, 'opt-out')}
                     for batch in batches]
        gate._reuse(projected, metrics, reasons)
        gate._timings(projected, metrics, reasons)
        gain = metrics.get('cached_ttft_s')
        if gain is None:
            return dict(passed=False, eligible=False, reasons=reasons, metrics=metrics)
        draws = []
        rng = random.Random(p.panel.SEED)
        for _ in range(10000):
            sample = rng.choices(SIBLINGS, k=len(SIBLINGS))
            left, trial, right = (median(batch[n]['ttft_s'] for n in sample) for batch in batches)
            draws.append(min(left, right)/trial)
        draws.sort()
        ci = [draws[249], draws[9749]]
        gain['paired_flank_ci95'] = ci
        left, trial, right = gain['medians']
        if trial > .95*min(left, right) or gain['worst_gain'] <= gain['noise'] or ci[0] <= 1:
            reasons.append('insufficient paired timing improvement')
        for side in ('a', 'b'):
            values = [median(batch[f'resume-{side}-{i}']['ttft_s'] for i in range(1, 7)) for batch in batches]
            metrics['resume_'+side] = values
            if values[1] > 1.03*min(values[0], values[2]):
                reasons.append('private resume regression')
    return dict(passed=not reasons, eligible=False, screening_only=True,
                reasons=sorted(set(reasons)), metrics=metrics)


def execute(window, fixtures, validate):
    spec = window.plan['spec']
    p.need(spec['mode'] == 'isolation-only' and spec['cases'] == manifest(fixtures), 'plan drift')
    def compare(win):
        arms = []
        for label in ('A1', 'B', 'A2'):
            def run(chat, budget, emit, slots, abort, label=label):
                return measure(chat, budget, emit, fixtures, spec['cases'], label == 'B',
                               spec['case_s'], spec['warm_s'])
            arms.append(win.arm(label, win.plan['trial'], run, validate))
        return decide(arms)
    return window.execute(compare)
