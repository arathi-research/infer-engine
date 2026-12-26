"""Two independent writers, each shared by three failure-only policy views."""
from collections import Counter
from functools import partial
import math
from time import monotonic as now

import deep256_agent_panel as agent
import deep256_campaign as c
import deep256_panel as p
import deep256_repairs as repairs
import deep256_retry_stats as retry_stats

WORKERS = ('writer1', 'writer2')
SWEEPS = ('A1', 'B', 'A2')
TRANSFER_FEEDBACK = ('The previous attempt did not provide a verified replacement. Start from the original function. '
                     'Return only the corrected function in one python fenced block.')
FEEDBACK = {**repairs.FAILURES, 'mismatch': repairs.MISMATCH,
            'format': 'Return just one python fenced code block.',
            'short': 'Expected a short replacement function.', 'utf8': 'Expected valid UTF-8.'}
REASON_BUDGET = 128
HEADROOM_S = 3
UNAVAILABLE = ('unsupported', 'ineffective')
SIGNED = ('name', 'request', 'prompt', 'answer', 'finish', 'n', 'out', 'cached', 'thought',
          'primary_ok', 'holdout', 'verified', 'code', 'feedback')
COUNTS = ('prompt_n', 'predicted_n', 'cache_n', 'draft_n', 'draft_n_accepted')
TIMINGS = ('queue_s', 'ttft_s', 'visible_ttft_s', 'reply_s', 'verdict_s')
need = p.need


def _retry_pair(task, feedback):
    if feedback == 'neutral':
        prompt = task.prompt + '\n\n' + TRANSFER_FEEDBACK
    else:
        prompt = agent._retry(task, FEEDBACK[feedback]).body['messages'][0]['content']
    off = dict(c.off(prompt), reasoning_budget_tokens=REASON_BUDGET)
    low = dict(off, reasoning_effort='low')
    del low['chat_template_kwargs']
    return off, low


def _binding(body, fixtures):
    render, n = fixtures.measure(body)
    need(type(n) is int and 0 < n <= p.CONTEXT-body['max_tokens'], 'effort render exceeds slot')
    return dict(request=p.digest(body), prompt=render, n=n, cap=body['max_tokens'])


def prepare(run, track, fixtures):
    need(track == 'effort', 'wrong effort track')
    entries = []
    for i, task in enumerate(c.tasks()):
        writer = _binding(c.off(task.prompt), fixtures)
        variants = {}
        for variant in FEEDBACK if i < 16 else ('neutral',):
            off, low = _retry_pair(task, variant)
            variants[variant] = dict(visible=p.digest(off['messages']), off=_binding(off, fixtures),
                                     low=_binding(low, fixtures))
        entries.append(dict(name=task.name, checks=c.checks(task), writer=writer, retries=variants))
    # 16 s predecessor release. Per arm: 16 s startup/warm-up, 25 s writers
    # and tool, 22 s sweeps, 12 s drain. Always preserve two final checks.
    arm_s = 75 + 2*c.CHECK_SECONDS
    return dict(profile='SOLO', minimum_s=16+75+arm_s, arm_s=arm_s, order=list(WORKERS), sweeps=list(SWEEPS),
                task_ids=[e['name'] for e in entries], entries=entries, tool=_binding(c.tool_body(), fixtures),
                primary='verified_per_hour', retry_trigger='primary_failure', cache_prompt=False,
                strata_checkpoint=False, max_tokens=c.CAP, reasoning_budget_tokens=REASON_BUDGET,
                intervention={'A1': 'off', 'B': 'low', 'A2': 'off'})


def _match(row, binding):
    need(all(row[k] == v for k, v in binding.items()), 'effort request or native render drift')


def _feedback(entry, verdict):
    if verdict['ok']:
        return None
    if 'neutral' in entry['retries']:
        return 'neutral'
    for code, reason in FEEDBACK.items():
        if verdict['reason'] == reason:
            return code
    need(False, 'unrecognized primary feedback')


def retry_route(feedback):
    """The offline candidate sees primary feedback only, never holdout or retry verdicts."""
    if feedback is None:
        return 'none'
    need(feedback == 'neutral' or feedback in FEEDBACK, 'unknown retry feedback')
    return 'low' if feedback in ('mismatch', 'neutral') else 'off'


def _sample(chat, body, binding, fixtures, name, emit, *, policy=None):
    need(p.digest(body) == binding['request'], 'effort request drift before send')
    row = chat(body)
    try:
        render = c.validate(row, body, fixtures, low=policy == 'B')
        sample = c.sample(name, body, row, render)
        sample['cap'] = body['max_tokens']
        _match(sample, binding)
    except p.Invalid as exc:
        if policy == 'B' and row['finish'] == 'stop' and not row['call_id']:
            details = row['usage'].get('completion_tokens_details')
            if str(exc) == 'invalid native reasoning_tokens' and (
                    'completion_tokens_details' not in row['usage'] or
                    isinstance(details, dict) and 'reasoning_tokens' not in details):
                return None, None, 'unsupported'
            if (str(exc) == 'ineffective reasoning intervention' and
                    type(details['reasoning_tokens']) is int and details['reasoning_tokens'] == 0 and not row['reasoning']):
                return None, None, 'ineffective'
        # An arrived but invalid reply is not an unsent job or a scored failure.
        emit(dict(c.unscored(name, row, rejected=True), policy=policy))
        raise
    return sample, row['content'], None


def _case(chat, budget, fixtures, task, entry, body, binding, emit, *, lineage=None):
    reserve = entry['checks']*c.CHECK_SECONDS
    need(budget() > reserve+HEADROOM_S, 'insufficient effort checker reserve before send')
    started = now()

    def remaining():
        left = budget()-reserve
        need(left > 0, 'effort send exhausted checker reserve')
        return left

    row, content, status = _sample(partial(chat, check=remaining), body, binding, fixtures, task.name, emit,
                                   policy=lineage['policy'] if lineage else None)
    if status:
        return dict(event='retry_unavailable', **lineage, status=status, name=task.name)
    need(budget() > reserve, 'late effort checker admission')
    verdict = c.grade(task, content)
    budget()
    row.update(event='retry' if lineage else 'writer', primary_ok=verdict['ok'], holdout=verdict['holdout'],
               verified=verdict['verified'], code=verdict['code'], verdict_s=now()-started)
    if lineage:
        row.update(lineage)
    else:
        row['feedback'] = _feedback(entry, verdict)
    return row


def _seal(worker, writers):
    failures = [dict(name=w['name'], parent=w['answer'], feedback=w['feedback'])
                for w in writers if not w['primary_ok']]
    return dict(event='failure_roster', worker=worker, failures=failures, seal=p.digest([worker, failures]))


def _measure(chat, budget, emit, slots, abort, *, fixtures, worker, spec):
    tasks = c.tasks()
    need([t.name for t in tasks] == spec['task_ids'] == [e['name'] for e in spec['entries']], 'effort task drift')
    need(budget() > HEADROOM_S, 'insufficient effort warm-up time')
    c.warm(chat, fixtures, emit)
    writers = []
    start = now()
    roster = list(zip(tasks, spec['entries'], strict=True))
    for task, entry in roster:
        row = _case(chat, budget, fixtures, task, entry, c.off(task.prompt), entry['writer'], emit)
        writers.append(row)
        emit(row)
    sealed = _seal(worker, writers)
    emit(sealed)  # The owner durably appends this before any policy request.
    need(budget() > HEADROOM_S, 'insufficient effort tool time')
    tool_start = now()
    tool, _, _ = _sample(chat, c.tool_body(), spec['tool'], fixtures, 'tool', emit)
    tool.update(event='tool', seconds=now()-tool_start)
    emit(tool)
    failures = {f['name']: f for f in sealed['failures']}
    retry_tasks = []
    # All three sweeps start from the same original functions and sealed primary-only feedback.
    for task, entry in roster:
        if task.name in failures:
            failure = failures[task.name]
            variant = entry['retries'][failure['feedback']]
            bodies = _retry_pair(task, failure['feedback'])
            need(p.digest(bodies[0]['messages']) == variant['visible'], 'effort visible retry text drift')
            retry_tasks.append((task, entry, failure, variant, bodies))
    result = dict(worker=worker, spec=p.digest(spec), task_ids=spec['task_ids'], writers=writers, roster=sealed,
                  tool=tool, shared_s=now()-start, sweeps=[], status='complete' if retry_tasks else 'empty')
    if not retry_tasks:
        return result
    for label in SWEEPS:
        low = label == 'B'
        cases = []
        start = now()
        for task, entry, failure, variant, bodies in retry_tasks:
            lineage = dict(policy=label, parent=failure['parent'], feedback=failure['feedback'],
                           visible=variant['visible'], roster=sealed['seal'])
            row = _case(chat, budget, fixtures, task, entry, bodies[low], variant['low' if low else 'off'],
                        emit, lineage=lineage)
            emit(row)
            if row['event'] == 'retry_unavailable':
                result.update(status=row['status'], unavailable=row)
                break
            cases.append(row)
        result['sweeps'].append(dict(policy=label, cases=cases, wall_s=now()-start))
        if result['status'] != 'complete':
            break
    return result


def execute(window, fixtures, validate):
    def compare(win):
        spec = win.plan['spec']
        need(spec['order'] == list(WORKERS) and spec['sweeps'] == list(SWEEPS), 'effort order drift')
        arms = []
        for label in WORKERS:
            arm = win.arm(label, win.plan['trial'], partial(_measure, fixtures=fixtures, worker=label, spec=spec),
                          validate)
            arms.append(arm)
            if arm['status'] in UNAVAILABLE:
                _verify(arm, spec)
                return dict(passed=False, speed=False, quality=False, disposition='blocked',
                            reasons=[arm['status']], stopped_at=label, first_pass=_first_pass(arm))
        return decide(arms, spec=spec)

    return window.execute(compare)


def _signature(row):
    return [*(row.get(k) for k in SIGNED), *(row['native'].get(k) for k in COUNTS)]


def _valid_counts(row, cap, finish, *, low=False):
    cached, n, out, thought = (row[k] for k in ('cached', 'n', 'out', 'thought'))
    native = row['native']
    need(row['finish'] == finish and row['cap'] == cap and
         all(type(x) is int for x in (cached, n, out, thought)) and
         0 <= cached <= n and 0 < n <= p.CONTEXT-cap and 0 < out <= cap and 0 <= thought <= out and
         (thought > 0) == low and all(type(native.get(k)) is int for k in COUNTS[:3]) and
         native['prompt_n']+cached == n and native['cache_n'] == cached and native['predicted_n'] == out,
         'invalid sealed effort counts or finish')


def _valid_case(row, *, low=False):
    _valid_counts(row, c.CAP, 'stop', low=low)
    need(type(row['primary_ok']) is bool and type(row['verified']) is bool and
         (row['holdout'] is None or type(row['holdout']) is bool) and
         row['verified'] == (row['primary_ok'] and row['holdout'] is not False) == (row['code'] == 'pass'),
         'invalid sealed effort verdict')
    times = [row[k] for k in TIMINGS]
    need(all(type(v) in (int, float) and 0 <= v < math.inf for v in times) and
         0 <= times[0] <= times[1] <= times[2] <= times[3] <= times[4] and times[3] > 0,
         'invalid sealed effort timings')


def _lineage(row, failure, seal, label):
    need((row['name'], row['parent'], row['feedback'], row['roster'], row['policy']) ==
         (failure['name'], failure['parent'], failure['feedback'], seal, label), 'unmatched retry lineage or order')


def _verify(arm, spec):
    names, writers, sweeps, status = (arm[k] for k in ('task_ids', 'writers', 'sweeps', 'status'))
    need(len(names) == len(set(names)) == 22 and [w['name'] for w in writers] == names, 'unmatched effort writer order')
    if spec is not None:
        need(arm['spec'] == p.digest(spec) and names == spec['task_ids'], 'unbound effort receipt')
    for i, writer in enumerate(writers):
        _valid_case(writer)
        allowed = FEEDBACK if i < 16 else ('neutral',)
        need(writer['event'] == 'writer' and (writer['feedback'] is None if writer['primary_ok'] else
                                              writer['feedback'] in allowed), 'retry not driven by primary feedback')
        if spec is not None:
            entry = spec['entries'][i]
            _match(writer, entry['writer'])
            need((writer['holdout'] is not None) == (entry['checks'] == 2), 'missing or unexpected writer holdout')
    sealed = _seal(arm['worker'], writers)
    need(arm['roster'] == sealed, 'invalid sealed failure roster')
    failures, seal = sealed['failures'], sealed['seal']
    tool = arm['tool']
    need(tool['event'] == 'tool' and tool['name'] == 'tool', 'missing sealed effort tool')
    _valid_counts(tool, 192, 'tool_calls')
    if spec is not None:
        _match(tool, spec['tool'])
    need(c._positive(arm['shared_s']) and c._positive(tool['seconds']) and
         sum(w['verdict_s'] for w in writers)+tool['seconds'] <= arm['shared_s']+1e-6,
         'effort common costs do not fit measured wall')
    expected = {'complete': SWEEPS, 'empty': (), **dict.fromkeys(UNAVAILABLE, SWEEPS[:2])}
    need(status in expected and [s['policy'] for s in sweeps] == list(expected[status]) and
         (status != 'empty') == bool(failures) and (status in UNAVAILABLE) == ('unavailable' in arm),
         'incomplete or unexpected effort sweeps')
    indexes = {name: i for i, name in enumerate(names)}
    visible = {}
    for sweep in sweeps:
        label, cases = sweep['policy'], sweep['cases']
        low = label == 'B'
        stopped = low and status in UNAVAILABLE
        need(len(cases) < len(failures) if stopped else len(cases) == len(failures), 'unmatched retry roster')
        need(c._positive(sweep['wall_s']) and sum(r['verdict_s'] for r in cases) <= sweep['wall_s']+1e-6,
             'effort retry costs do not fit measured wall')
        for row, failure in zip(cases, failures):
            _valid_case(row, low=low)
            _lineage(row, failure, seal, label)
            need(row['event'] == 'retry' and visible.setdefault(row['name'], row['visible']) == row['visible'],
                 'unmatched visible retry text')
            index = indexes[row['name']]
            need((row['holdout'] is None) == (writers[index]['holdout'] is None), 'unmatched retry holdout')
            if spec is not None:
                variant = spec['entries'][index]['retries'][row['feedback']]
                need(row['visible'] == variant['visible'], 'unbound visible retry text')
                _match(row, variant['low' if low else 'off'])
        if stopped:
            stop = arm['unavailable']
            _lineage(stop, failures[len(cases)], seal, label)
            need(stop['event'] == 'retry_unavailable' and stop['status'] == status and
                 stop['visible'] == visible[stop['name']], 'invalid unavailable retry receipt')
    return sealed


def _view(arm, sweep):
    retries = {row['name']: row for row in sweep['cases']}
    keys = (*COUNTS, 'prompt_ms', 'predicted_ms')
    tasks, stats = [], {k: [] for k in TIMINGS}
    native = {k: arm['tool']['native'].get(k, 0) for k in keys}
    for writer in arm['writers']:
        retry = retries.get(writer['name'])
        attempts = (writer, retry) if retry else (writer,)
        seconds = sum(r['verdict_s'] for r in attempts)
        tasks.append(dict(name=writer['name'], seconds=seconds, checks=[dict(ok=r['verified']) for r in attempts]))
        for key in TIMINGS:
            stats[key].append(seconds if key == 'verdict_s' else writer[key])
        for row in attempts:
            for k in keys:
                native[k] += row['native'].get(k, 0)
    solved = [t['name'] for t in tasks if t['checks'][-1]['ok']]
    names = arm['task_ids']
    wall = arm['shared_s']+sweep['wall_s']
    failed = Counter((retries.get(w['name']) or w)['code'] for w, t in zip(arm['writers'], tasks, strict=True)
                     if not t['checks'][-1]['ok'])
    return tasks, dict(rate=3600*len(solved)/wall, wall_s=wall, tool_s=arm['tool']['seconds'], native=native,
                       original=[n for n in names[:16] if n in solved], transfer=[n for n in names[16:] if n in solved],
                       failures=dict(failed), writer_latency={k: c.summary(v) for k, v in stats.items() if k != 'verdict_s'},
                       verdict_latency=c.summary(stats['verdict_s']),
                       retry_latency={k: c.summary(r[k] for r in retries.values()) for k in TIMINGS},
                       retry_visible_tps=c.summary((r['out']-r['thought'])/r['reply_s'] for r in retries.values()),
                       retry_thought_tokens=sum(r['thought'] for r in retries.values()))


def _first_pass(arm):
    names = [w['name'] for w in arm['writers'] if w['verified']]
    originals = set(arm['task_ids'][:16])
    return dict(original=[n for n in names if n in originals], transfer=[n for n in names if n not in originals])


def _assess(arm):
    paired, reports = zip(*(_view(arm, sweep) for sweep in arm['sweeps']), strict=True)
    a, b, z = reports
    solve = [set(r['original']+r['transfer']) for r in reports]
    lost, gained = (solve[0] | solve[2])-solve[1], solve[1]-(solve[0] | solve[2])
    x, y, w = (s['cases'] for s in arm['sweeps'])
    stable = [_signature(r) for r in x] == [_signature(r) for r in w]
    cache = all(l['cached'] == m['cached'] == r['cached'] for l, m, r in zip(x, y, w, strict=True))
    observations = [[(int(t['checks'][-1]['ok']), t['seconds']) for t in triple] for triple in zip(*paired, strict=True)]
    fixed = [r['wall_s']-sum(t['seconds'] for t in tasks) for tasks, r in zip(paired, reports, strict=True)]
    ci = c.bootstrap(observations, fixed=fixed)
    fast, slow = max(a['rate'], z['rate']), min(a['rate'], z['rate'])
    ratio, drift = (b['rate']/fast, fast/slow) if slow else (None, None)
    shared = len(set.intersection(*solve) & set(arm['task_ids'][:16]))
    enough = len(x) >= 6
    safe = stable and cache and not lost and enough
    # Writer work is shared. Only retries can introduce a new latency cost.
    latency_ok = all(b['retry_latency'][key]['median'] <= 1.03*min(r['retry_latency'][key]['median'] for r in (a, z))
                     for key in ('ttft_s', 'visible_ttft_s', 'reply_s'))
    throughput_ok = b['retry_visible_tps']['median'] >= .97*max(r['retry_visible_tps']['median'] for r in (a, z))
    speed = (safe and latency_ok and throughput_ok and shared >= 6 and ratio is not None and
             ratio >= 1.05 and ratio > max(1., drift) and
             ci[0] is not None and ci[0] > 1 and b['wall_s'] <= 1.03*min(a['wall_s'], z['wall_s']))
    quality = safe and len(gained) >= 2 and ratio is not None and ratio >= .85
    return dict(status='complete', retry_count=len(x), off_controls_match=stable, matched_cache=cache,
                shared_original=shared, gained=sorted(gained), lost=sorted(lost), ratio=ratio, drift=drift, ci95=ci,
                ratios_vs_controls=[b['rate']/r['rate'] if r['rate'] else None for r in (a, z)],
                first_pass=_first_pass(arm), reports=dict(zip(SWEEPS, reports, strict=True)),
                original_policy=retry_stats.compare(*(rows[:16] for rows in paired)), speed=speed, quality=quality,
                latency_ok=latency_ok, throughput_ok=throughput_ok)


def decide(arms, *, spec=None):
    """Score sealed panels; never pool duplicate writer opportunities as independent draws."""
    need([a['worker'] for a in arms] == list(WORKERS), 'missing, repeated or reordered effort worker')
    left, right = arms
    need(left['task_ids'] == right['task_ids'] and left['spec'] == right['spec'], 'unmatched effort worker plans')
    rosters = [_verify(arm, spec) for arm in arms]
    reports = [_assess(arm) if arm['status'] == 'complete' else
               dict(status=arm['status'], retry_count=len(roster['failures']), first_pass=_first_pass(arm),
                    completed_retries={s['policy']: len(s['cases']) for s in arm['sweeps']})
               for arm, roster in zip(arms, rosters, strict=True)]
    if any(r['status'] != 'complete' for r in reports):
        return dict(passed=False, speed=False, quality=False, disposition='blocked',
                    reasons=sorted({r['status'] for r in reports if r['status'] != 'complete'}), workers=reports)
    stable = ([_signature(r) for r in left['writers']] == [_signature(r) for r in right['writers']] and
              _signature(left['tool']) == _signature(right['tool']) and
              [_signature(r) for r in left['sweeps'][0]['cases']] == [_signature(r) for r in right['sweeps'][0]['cases']])
    same_gain = reports[0]['gained'] == reports[1]['gained']
    reasons = []
    if not stable or not all(r['off_controls_match'] for r in reports):
        reasons.append('off-control-drift')
    if not all(r['matched_cache'] for r in reports):
        reasons.append('retry-cache-drift')
    if any(r['lost'] for r in reports):
        reasons.append('solve-loss')
    if not same_gain:
        reasons.append('different-gain-identities')
    if any(r['retry_count'] < 6 for r in reports):
        reasons.append('insufficient-retry-samples')
    speed = not reasons and all(r['speed'] for r in reports)
    quality = not reasons and not speed and all(r['quality'] for r in reports)
    if not reasons and not (speed or quality):
        reasons.append('no-consistent-qualifying-gain')
    return dict(passed=speed or quality, speed=speed, quality=quality, reasons=reasons,
                disposition='speed-screen' if speed else 'quality-screen' if quality else 'retain', workers=reports)
