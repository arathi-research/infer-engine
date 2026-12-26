"""Read-only composition audit. Never acquires a service lease or admits a model.

RUN/sources.json binds each public track to issue, pr, head, code, evidence
and a private run basename. Use the original campaign directory, even after a
stop. This reducer does not issue, replace or retire ledger reservations.
"""
import hashlib
from itertools import combinations
import json
import math
import re

import deep256_campaign as c
import deep256_campaign_guard as guard
import deep256_campaign_effort as effort
import deep256_campaign_overlap as overlap
import deep256_campaign_prefix as prefix
import deep256_campaign_remainder as remainder
from deep256_campaign_profile import Profile
import deep256_campaign_width as width
import deep256_panel as p
from deep256_panel import need

SINGLES = tuple(name for name in guard.CAPS if name not in ('combined', 'confirm'))


def _sealed(path, sha=None):
    guard.owned(path, mode=0o400)
    data = path.read_bytes()
    if sha is not None:
        need(hashlib.sha256(data).hexdigest() == sha, 'receipt digest mismatch')
    return json.loads(data)


def _bindings(rows):
    need([r['track'] for r in rows] == list(SINGLES), 'incomplete or reordered singles')
    for key in ('issue', 'pr'):
        need(all(type(r[key]) is int and r[key] > 0 for r in rows), 'invalid public identity')
    need(len({r[k] for r in rows for k in ('pr', 'issue')}) == 2*len(rows), 'reused issue or PR')
    for key in ('head', 'code', 'evidence'):
        size = 64 if key == 'evidence' else 40
        need(len({r[key] for r in rows}) == len(rows) and
             all(re.fullmatch('[a-f0-9]{%d}' % size, r[key]) for r in rows), 'unbound source or receipt')


def _stop(directory, root):
    # A terminal unsafe row is deliberately not replayable by the admission
    # ledger. Read its immutable prefix and chain as evidence only.
    guard.private(directory, root)
    start = _sealed(directory/'start.json')
    guard.owned(directory/'ledger.jsonl', mode=0o600)
    rows = [json.loads(line) for line in (directory/'ledger.jsonl').read_text().splitlines()]
    need(len(rows) == 3 and rows[0] == start == guard.initial(start['boot'], start['at']),
         'not the single-window campaign')
    _, begin, end = rows
    need(begin['prev'] == guard.digest(start) and end['prev'] == guard.digest(begin) and
         begin['boot'] == end['boot'] == start['boot'] and begin['event'] == 'reserve' and
         begin['track'] == end['track'] == 'cuda-down' and begin['issue'] == end['issue'] and
         begin['seconds'] == guard.CAPS['cuda-down'] and start['at'] <= begin['at'] <= end['at'] and
         end['elapsed'] == end['at']-begin['at'] and end['event'] == 'finish' and
         end['outcome'] == 'unsafe' and end['restored'] is True, 'not a reconciled safety stop')
    return begin, end


def _native(directory, source, run, stop):
    plan = _sealed(run/'plan.json')
    need(plan['campaign'] == str(directory) and plan['run'] == str(run) and plan['commit'] == source['code'],
         'native plan identity mismatch')
    if source['track'] == 'avx-prefetch':
        decision = _sealed(run/'decision.json', source['evidence'])
        result = decision['result']
        need(decision['plan'] == guard.digest(plan) and not decision['deployment'] and
             result['serving'] is False, 'unexpected CPU serving result')
        reason = 'micro only' if result['micro']['passed'] else 'negative microbenchmark'
    else:
        begin, end = stop
        folder = run/'comparison'
        paging = _sealed(folder/'paging.json')
        need(begin['issue'] == source['issue'] and begin['plan'] == guard.digest(plan) and
             guard.digest([begin, end, paging]) == source['evidence'] and
             _sealed(folder/'phase0.json')['passed'] is True and
             _sealed(folder/'verified.json')['owner'] == _sealed(folder/'restored.json') and
             not (run/'decision.json').exists(), 'invalid stopped-device evidence')
        reason = 'unsafe window'
    return plan, reason


def _reproduce(specs, fixtures, run):
    # Re-render even validly sealed input: a stale or mis-sized fixture is not
    # verified merely because its digest and cardinality match a registry.
    for track, handler in (('effort', effort), ('mixed-prefix', prefix), ('cpu-overlap', overlap)):
        need(handler.prepare(run, track, fixtures) == specs[track], 'policy fixture drift: '+track)
    for track in width.PROFILES:
        actual = specs[track]
        expected = width.prepare(run, track, fixtures)
        # Per-wave counts became explicit in the quad increment. The duo
        # receipt binds the same counts through the ordered groups and peak.
        if track == 'duo' and 'wave_checks' not in actual:
            expected.pop('wave_checks')
        need(expected == actual, 'batch recipe, diagnostic or schedule drift: '+track)


def _settings(specs, cases):
    # Match the underlying independent jobs, not just their number. A policy
    # can change retries, never the originals, tool contract or case order.
    writers = cases[1:23]
    names = [row['name'] for row in writers]
    checks = [c.checks(t) for t in c.tasks()]
    need(len(cases) == 25 and names == [t.name for t in c.tasks()] and
         [r['name'] for r in cases[23:]] == ['tool0', 'tool1'] and cases[23]['request'] != cases[24]['request'],
         'common workload drift')
    effort = specs['effort']['entries']
    for entry, writer, count in zip(effort, writers, checks, strict=True):
        need(entry['name'] == writer['name'] and entry['checks'] == count and
             entry['writer'] == dict(request=writer['request'], prompt=writer['render'],
                                     n=writer['n'], cap=writer['cap']), 'writer or grading lineage drift')
    schedule = specs['cpu-overlap']
    need(schedule['tasks'] == names and schedule['checks'] == checks and
         schedule['blocks'] == [4, 4, 4, 4, 4, 2] and schedule['tool_index'] == 0, 'block schedule drift')
    prefix = specs['mixed-prefix']
    need(prefix['mode'] == 'isolation-only' and len(prefix['cases']) == 34 and
         len({r['render'] for r in prefix['cases']}) == 34, 'not a complete isolation fixture')
    for track, profile in width.PROFILES.items():
        spec = specs[track]
        need(spec['profile'] == profile.name and spec['width'] == profile.width and
             spec['task_ids'] == names and spec['groups'] == width.groups(profile.width) and
             len({r['render'] for r in spec['diagnostic']}) == profile.width, 'batch workload drift')
        profile.argv(spec['trial'])
    need(specs['duo']['draft'] == specs['quad']['draft'] and len(specs['duo']['draft']) == 4,
         'different batch drafts')
    return dict(writers=len(names), checks=sum(checks), tools=2, blocks=len(schedule['blocks']),
                manifest=guard.digest(cases), diagnostic_renders=34, cases=names)


def matrix(singles):
    """Keep structural compatibility separate from a positive serving result."""
    need(tuple(singles) == SINGLES, 'incomplete track order')
    pairs = []
    for left, right in combinations(singles, 2):
        a, b = singles[left], singles[right]
        obstacles = [name for name in (left, right) if singles[name]['reason']]
        if a['profile'] != b['profile']:
            obstacles.append('different profiles')
        if a['panel'] != b['panel']:
            obstacles.append('different coding panels')
        pairs.append(dict(tracks=[left, right], obstacles=obstacles))
    return pairs


def compare(arms, *, lossless=True):
    """Score only matched serial coding brackets, never multiply single gains.

    Inputs are chronological: [stock,] stronger, pair, stronger [,stock].
    A shorter block has no stock estimate. This function cannot grant a lease.
    """
    need(len(arms) in (3, 5), 'unpaired interaction bracket')
    keys = ('request', 'prompt', 'n')
    def inputs(arm):
        return [[row[k] for k in keys] for row in (*arm['cases'], arm['tool'])]
    identity = inputs(arms[0])
    for arm in arms:
        # Admissions and durable receipt writes are outside the case clocks.
        # compare() charges that time once as part of the measured wall.
        need(inputs(arm) == identity and arm['tool']['finish'] == 'tool_calls' and
             arm['tool']['answer'] == arms[0]['tool']['answer'] and
             c._positive(arm['wall_s']) and c._positive(arm['tool_s']) and
             sum(row['verdict_s'] for row in arm['cases'])+arm['tool_s'] <= arm['wall_s']+1e-6,
             'unmatched jobs, tool or serial costs')
    i = len(arms)//2
    incremental = c.compare(arms[i-1:i+2], lossless=lossless)
    net = c.compare([arms[0], arms[i], arms[-1]], lossless=lossless) if i == 2 else None
    return dict(incremental=incremental, net=net, passed=incremental['passed'] and net is not None and net['passed'])


def headroom(fixtures):
    """Independent per-slot token accounting, not retrieval or capacity proof."""
    rows = []
    for profile in Profile:
        for depth in (profile.context//2, 260000 if profile is Profile.SOLO else 128000):
            for slot in range(profile.width):
                tag = f'confirm:{profile.name}:{slot}:{depth}'
                body, expected = fixtures.needle(depth+32, tag)
                render, tokens = fixtures.measure(body)
                cap = body['max_tokens']
                need(not body['cache_prompt'] and not body['strata_checkpoint'] and cap == 128 and
                     depth <= tokens <= depth+128 and tokens+cap <= profile.context and
                     len(set(expected.split())) == 3, 'unusable confirmation probe')
                rows.append(dict(profile=profile.name, slot=slot, target=depth, render=render, n=tokens,
                                 cap=cap, answer=p.digest(expected), spare=profile.context-tokens-cap))
    need(len({r['render'] for r in rows}) == len({r['answer'] for r in rows}) == len(rows),
         'shared key or prompt across independent slots')
    return rows


def audit(run, root, directory, fixtures, *, ledger=None, after_paging=None):
    marked = any(p.exists() or p.is_symlink() for p in (directory/'paging-review.json', directory/'remainder.jsonl'))
    need(marked == (ledger is not None) == (after_paging is not None), 'reviewed remainder required')
    rows = _sealed(run/'sources.json')
    _bindings(rows)
    stop = _stop(directory, root)
    live = remainder.reservations(directory, ledger, stop[1]) if marked else {}
    need(set(live) <= set(SINGLES[2:]), 'not a serving-only remainder')
    baseline = c.manifest(fixtures)
    singles, specs, bindings = {}, {}, []
    for source in rows:
        track = source['track']
        folder = root/source['run']
        guard.private(folder, root, source['issue'])
        if track in live or track in ('avx-prefetch', 'cuda-down'):
            if track in live:
                obj, reason = remainder.serving(directory, source, folder, live[track], after_paging)
            else:
                obj, reason = _native(directory, source, folder, stop)
            bindings.append(guard.digest([obj['binary'], obj['cfg'], obj['controls'], obj['independent']]))
            cases = obj['cases']
        else:
            obj = _sealed(folder/'offline.json', source['evidence'])
            need(obj['offline'] is True and obj['started_workers'] == 0 and not (folder/'comparison').exists()
                 and obj['revision'] == source['code'], 'not an offline-only receipt')
            cases = obj['manifest']
            reason = 'offline only'
            if obj['spec']['minimum_s'] >= guard.CAPS[track]-guard.RESERVE:
                reason = 'exceeds work cap'
        need(obj['track'] == track and obj['issue'] == source['issue'] and cases == baseline and
             obj['fixtures'] == fixtures.digest, 'unmatched common inputs')
        spec = specs[track] = obj['spec']
        panel = {'effort': 'retries', 'mixed-prefix': 'isolation', 'duo': 'pairs', 'quad': 'quartets'}.get(
            track, 'writers')
        singles[track] = dict(reason=reason, profile=spec['profile'], panel=panel,
                              **{k: source[k] for k in ('issue', 'pr', 'head', 'code', 'evidence')})
    need(len(set(bindings)) == 1, 'different binary, model or independent graders')
    _reproduce(specs, fixtures, run)
    workload = _settings(specs, baseline)
    pairs = matrix(singles)
    need(all(row['obstacles'] for row in pairs) and all(row['reason'] for row in singles.values()),
         'a serving lead requires separate comparison')
    report = dict(singles=singles, pairs=pairs, workload=workload, headroom=headroom(fixtures),
                  controls=bindings[0], charged_s=0, measured=False, deployment=False,
                  confirmation='no eligible end-to-end candidate', ledger=guard.digest(stop))
    if marked:
        report.update(review_tip=ledger.prev, cumulative_s=ledger.used, attempts=list(live))
    return report


def review(run, directory, issue, code, *, after_paging=None):
    import deep256_host as h
    need({path.name for path in run.iterdir()} == {'sources.json'}, 'composition run already used')
    fixtures = p.fixtures()
    if after_paging is None:
        report = audit(run, h.D, directory, fixtures)
    else:
        with guard.locked(directory, h.D, h.rt.boot_id(), after_paging=after_paging) as ledger:
            report = audit(run, h.D, directory, fixtures, ledger=ledger, after_paging=after_paging)
    h.save(run/'offline.json', dict(issue=issue, track='combined', revision=code, **report))
    print('Offline composition:', len(report['pairs']), 'pairs;', report['confirmation'])
