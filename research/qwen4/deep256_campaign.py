"""Portable Qwen coding panel. Only the existing sandbox can execute submissions."""
from collections import Counter
from functools import lru_cache
import math
import random
import re
from statistics import median
import time

import deep256_agent_qwen as qwen
from deep256_campaign_profile import Profile
from deep256_nano_panel import CHECK_SECONDS
import deep256_panel as p
from deep256_panel import need
import deep256_prefix_audit as audit
import deep256_repairs as repairs

CAP = 768
TOOL_PROMPTS = ('Call read_file exactly once with path policy.txt. Return only the tool call.',
                'Use read_file once to read policy.txt. Respond with the tool call only.')


@lru_cache(maxsize=1)
def tasks():
    original = repairs.tasks(expanded=True)
    holdouts, transfer = audit.suites()
    result = (*original, *(f.task for f in transfer.values()))
    need(len(original) == 16 and len(holdouts) == 4 and len(result) == len({t.name for t in result}) == 22,
         'unpaired coding roster')
    return result


def checks(task):
    return 1 + int(task.name in audit.suites()[0])


def off(text, cap=CAP):
    return qwen._request(p._body([p._user(text)], cap))


def tool_body(index=0):
    return dict(off(TOOL_PROMPTS[index], 192), tools=[p.panel.TOOL], parallel_tool_calls=False)


def manifest(fixtures):
    rows = [('warm', off('Reply with exactly OK.', 32))]
    rows.extend((task.name, off(task.prompt)) for task in tasks())
    rows.extend((f'tool{i}', tool_body(i)) for i in range(2))
    result = []
    for name, body in rows:
        render, n = fixtures.measure(body)
        need(0 < n <= 131072-body['max_tokens'], 'fixture outside slot')
        result.append(dict(name=name, request=p.digest(body), render=render, n=n, cap=body['max_tokens']))
    return result


def validate(row, body, fixtures, *, profile=Profile.SOLO, low=False):
    """Check native counts against the rendered request, not an estimated prompt size."""
    render, expected = fixtures.measure(body)
    n, out, cached = p.native_counts(row['usage'], row['timings'], profile=profile)
    need(row['model'] == profile.model and body['seed'] == 173 and body['temperature'] == 0
         and (n, out, cached) == (row['prompt_tokens'], row['completion_tokens'], row['cached_tokens'])
         and n == expected and n+body['max_tokens'] <= profile.context and out <= body['max_tokens'],
         'wrong private model, recipe, prompt or cap')
    thought = p._count(row['usage'].get('completion_tokens_details'), 'reasoning_tokens')
    need(thought <= out and not re.search(r'</?(?:think|tool_call|tool_response)\b|<\|im_(?:start|end)\|>',
                                          row['content'], re.I), 'hidden markup or token count')
    if low:
        need(body.get('reasoning_effort') == 'low' and 'chat_template_kwargs' not in body and
             body.get('reasoning_budget_tokens') == 128 and thought > 0 and row['reasoning'].strip(),
             'ineffective reasoning intervention')
    else:
        need(body.get('chat_template_kwargs') == {'enable_thinking': False} and 'reasoning_effort' not in body
             and not thought and not row['reasoning'], 'reasoning leaked into off arm')
    if body.get('tools'):
        need(body['tools'] == [p.panel.TOOL] and body['max_tokens'] == 192 and p._grant(row, 'policy.txt'),
             'wrong tool contract')
    else:
        need(row['finish'] == 'stop' and row['content'].strip() and not row['call_id'] and not row['tool_name']
             and not row['tool_args'] and not p._loop(row['content']), 'nonterminal or malformed text')
    return render


def grade(task, text):
    """Feedback is primary-only. Independent verdicts must never trigger retries."""
    holdouts, transfer = audit.suites()
    if task.name in transfer:
        fixture = transfer[task.name]
        need(fixture.task == task, 'transfer prompt drift')
        primary = audit.check(fixture, text)
    else:
        primary = repairs.grade(task, text, expanded=True)
    extra = audit.check(holdouts[task.name], text)['ok'] if task.name in holdouts else None
    verified = primary['ok'] and extra is not False
    code = 'pass' if verified else 'holdout' if primary['ok'] else 'format'
    if not primary['ok']:
        reasons = {**repairs.FAILURES, 'mismatch': repairs.MISMATCH}
        code = next((k for k, v in reasons.items() if primary['reason'] == v), 'format')
    return dict(**primary, holdout=extra, verified=verified, code=code)


def unscored(name, row, *, rejected):
    """Only bounded transport metadata, never unvalidated free text or a partial score."""
    finish = row.get('finish')
    counts = {k: row[k] for k in ('prompt_tokens', 'completion_tokens', 'cached_tokens')
              if type(row.get(k)) is int and row[k] >= 0}
    return dict(name=name, event='invalid_output' if rejected else 'ungraded_sibling',
                finish=finish if finish in ('stop', 'length', 'tool_calls') else 'other', **counts)


def sample(name, body, row, render, *, queue_s=0.0):
    """No free-form text, tool IDs or reasoning content in persistent evidence."""
    timings = row['timings']
    native = {k: timings[k] for k in ('prompt_n', 'predicted_n', 'cache_n', 'draft_n', 'draft_n_accepted',
                                      'prompt_ms', 'predicted_ms', 'prompt_per_second', 'predicted_per_second')
              if type(timings.get(k)) in (int, float) and 0 <= timings[k] < math.inf}
    visible = row['visible_ttft_s']
    return dict(name=name, prompt=render, request=p.digest(body), answer=p.digest(
                [row['content'], row['tool_name'], row['tool_args']]), finish=row['finish'], n=row['prompt_tokens'],
                out=row['completion_tokens'], cached=row['cached_tokens'], native=native,
                thought=row['usage']['completion_tokens_details']['reasoning_tokens'], queue_s=queue_s,
                ttft_s=queue_s+row['ttft_s'], visible_ttft_s=queue_s+visible if visible is not None else None,
                reply_s=queue_s+row['wall_s'])


def warm(chat, fixtures, emit, *, profile=Profile.SOLO):
    body = off('Reply with exactly OK.', 32)
    row = chat(body)
    key = validate(row, body, fixtures, profile=profile)
    need(row['content'].strip() == 'OK', 'incorrect warm-up')
    emit(sample('warm', body, row, key))


def serial(chat, budget, emit, fixtures, *, order=None):
    roster = tasks() if order is None else order
    need(len(roster) == 22 and set(roster) == set(tasks()), 'invalid writer roster')
    warm(chat, fixtures, emit)
    cases = []
    start = time.monotonic()
    for task in roster:
        reserve = checks(task)*CHECK_SECONDS
        need(budget() > reserve+3, 'insufficient grading reserve')
        sent = time.monotonic()
        body = off(task.prompt)
        row = chat(body)
        case = sample(task.name, body, row, validate(row, body, fixtures))
        need(budget() > reserve, 'late grader admission')
        verdict = grade(task, row['content'])
        case.update(verified=verdict['verified'], code=verdict['code'], holdout=verdict['holdout'],
                    verdict_s=time.monotonic()-sent)
        cases.append(case)
        emit(case)
    tool_start = time.monotonic()
    body = tool_body()
    row = chat(body)
    tool = sample('tool', body, row, validate(row, body, fixtures))
    emit(tool)
    end = time.monotonic()
    return dict(cases=cases, tool=tool, tool_s=end-tool_start, wall_s=end-start)


def summary(values):
    ordered = sorted(values)
    need(ordered and all(type(v) in (float, int) and 0 <= v < math.inf for v in ordered), 'invalid observations')
    return dict(median=median(ordered), p95=ordered[math.ceil(.95*len(ordered))-1])


def _positive(v):
    return type(v) in (int, float) and 0 < v < math.inf


def bootstrap(batches, *, fixed=(0, 0, 0)):
    """Each matched block contains (verified solves, elapsed s) for A1, B, A2.

    Shared costs such as a tool outside all blocks are paid once per draw.
    A draw with no control solves cannot supply a rate ratio.
    """
    need(len(batches) >= 6 and len(fixed) == 3 and all(type(x) in (int, float) and 0 <= x < math.inf for x in fixed)
         and all(len(b) == 3 and all(type(n) is int and n >= 0 and _positive(t) for n, t in b) for b in batches),
         'incomplete or invalid whole-block comparison')
    rng = random.Random(173)
    ratios = []
    for _ in range(10000):
        l, m, r = fixed
        a = b = c = 0
        for (na, ta), (nb, tb), (nc, tc) in rng.choices(batches, k=len(batches)):
            a += na
            b += nb
            c += nc
            l += ta
            m += tb
            r += tc
        faster = max(a/l, c/r)
        if not faster:
            # Conditioning on at least one control solve silently drops the
            # most uncertain clusters. Never certify a conditional interval.
            return [None, None]
        ratios.append((b/m)/faster)
    ratios.sort()
    return [ratios[math.ceil(q*len(ratios))-1] for q in (.025, .975)]


def score(arm, order):
    cases = arm['cases']
    need([row['name'] for row in cases] == list(order) and len(set(order)) == len(order) == 22,
         'missing, repeated or reordered writer')
    need(_positive(arm['wall_s']) and all(type(c['verified']) is bool and c['finish'] == 'stop'
         and _positive(c['verdict_s']) and (c['verified'] == (c['code'] == 'pass'))
         and not (c['verified'] and c['holdout'] is False) for c in cases), 'invalid verdict or wall')
    solved = [c['name'] for c in cases if c['verified']]
    stats = {k: summary(c[k] for c in cases) for k in ('queue_s', 'ttft_s', 'visible_ttft_s', 'reply_s', 'verdict_s')}
    identity = ('name', 'prompt', 'request', 'answer', 'finish', 'n', 'out', 'cached', 'thought')
    signature = p.digest([[c[k] for k in identity] for c in (*cases, arm['tool'])])
    return dict(solved=solved, wall_s=arm['wall_s'], rate=3600*len(solved)/arm['wall_s'], signature=signature,
                stats=stats, failures=dict(Counter(c['code'] for c in cases if not c['verified'])),
                native={k: sum(c['native'].get(k, 0) for c in cases) for k in
                        ('prompt_n', 'predicted_n', 'cache_n', 'prompt_ms', 'predicted_ms')})


def compare(arms, *, order=None, batches=None, fixed=None, lossless=True, width=False):
    """Compare only matched work. Changed answers or control drift remain visible."""
    names = [t.name for t in tasks()] if order is None else list(order)
    a, b, c = reports = [score(arm, names) for arm in arms]
    solves = [set(report['solved']) for report in reports]
    old = solves[0] | solves[2]
    lost, gained = sorted(old-solves[1]), sorted(solves[1]-old)
    originals = {t.name for t in tasks()[:16]}
    shared = len(set.intersection(*solves) & originals)
    for report, solved in zip(reports, solves):
        report.update(original=sorted(solved & originals), transfer=sorted(solved-originals))
    best, worst = max(a['rate'], c['rate']), min(a['rate'], c['rate'])
    ratio, drift = (b['rate']/best, best/worst) if worst else (None, None)
    if batches is None:
        batches = [[(int(v['verified']), v['verdict_s']) for v in triple] for triple in
                   zip(*(arm['cases'] for arm in arms), strict=True)]
        fixed = [arm['wall_s']-sum(v['verdict_s'] for v in arm['cases']) for arm in arms]
    need(fixed is not None and len(fixed) == 3, 'unbound block costs')
    for idx, report in enumerate(reports):
        need(sum(block[idx][0] for block in batches) == len(report['solved']) and
             math.isclose(fixed[idx]+sum(block[idx][1] for block in batches), report['wall_s'], abs_tol=1e-6),
             'blocks do not partition panel')
    ci = bootstrap(batches, fixed=fixed)
    reasons = []
    if a['signature'] != c['signature'] or solves[0] != solves[2]:
        reasons.append('unstable controls')
    if lossless and a['signature'] != b['signature']:
        reasons.append('changed answers or native counts')
    if lost or shared < 6:
        reasons.append('solve loss or insufficient shared solves')
    fields = [('ttft_s', 'median'), ('visible_ttft_s', 'median')]
    if width:
        if b['stats']['verdict_s']['p95'] > 1.03*min(r['stats']['verdict_s']['p95'] for r in (a, c)):
            reasons.append('release-to-verdict tail regression')
        unchanged = []
        for triple in zip(*(arm['cases'] for arm in arms), strict=True):
            need(all(len({r[k] for r in triple}) == 1 for k in ('request', 'prompt', 'n')),
                 'different jobs in the width bracket')
            if len({r['answer'] for r in triple}) == 1:
                unchanged.append(triple)
        if len(unchanged) < 6:
            reasons.append('insufficient matched writer latencies')
        else:
            for key, _ in fields:
                left, trial, right = (median(r[i][key] for r in unchanged) for i in range(3))
                if trial > 1.03*min(left, right):
                    reasons.append('unchanged writer latency regression')
                    break
    stable = not reasons
    if ratio is None or ratio < 1.05 or ratio <= drift or ci[0] is None or ci[0] <= 1:
        reasons.append('insufficient gain beyond drift or uncertainty')
    if (b['wall_s'] > 1.03*min(a['wall_s'], c['wall_s']) or any(
            b['stats'][key][q] > 1.03*min(r['stats'][key][q] for r in (a, c)) for key, q in fields)):
        reasons.append('latency regression')
    return dict(passed=not reasons, reports=reports, reasons=reasons, ratio=ratio, drift=drift, ci95=ci,
                shared_original=shared, gained=gained, lost=lost,
                quality=stable and len(gained) >= 2 and ratio is not None and ratio >= .85)
