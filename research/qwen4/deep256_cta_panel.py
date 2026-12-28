"""Matched short and checkpoint-continuation receipts for the CTA engine screen."""
import math
from statistics import median
from time import monotonic as now

import deep256_campaign as campaign
import deep256_campaign_mtp as mtp
from deep256_campaign_overlap import FAILURES, TOOL_S, WARM_S, WRITER_S
from deep256_panel import digest, need

ORDER = ('A1', 'B1', 'B2', 'A2')
REQUEST_S = 120
_SEED_ADMISSION_S = 60
_SEED_TARGET = 240384
_CONTEXT_MIN = 240000
_REUSED_MIN = 220000
_SEED_CAP = 128
_STOCK = ('A1', 'A2')
_TRIAL = ('B1', 'B2')
_DRAFT_KEYS = ('draft_n', 'draft_n_accepted')
_RATE_KEYS = ('prompt_per_second', 'predicted_per_second')
_NATIVE_KEYS = {'prompt_n', 'predicted_n', 'cache_n', 'prompt_ms', 'predicted_ms'}
_NATIVE_FIELDS = _NATIVE_KEYS.union(_DRAFT_KEYS, _RATE_KEYS)
_BASE_KEYS = {'name', 'prompt', 'request', 'answer', 'finish', 'n', 'out', 'cached', 'native',
              'thought', 'queue_s', 'ttft_s', 'visible_ttft_s', 'reply_s'}
_VERDICT_KEYS = ('primary', 'holdout', 'verified', 'code')
_VERDICT_FIELDS = {*_VERDICT_KEYS, 'verdict_s'}
_WIDTH = campaign.Profile.SOLO.context


def _long_jobs(fixtures):
    seed, answer = fixtures.needle(_SEED_TARGET, 'cta-engine', checkpoint=True)
    p = campaign.p
    history = [*seed['messages'], p.message('assistant', answer)]
    repairs = [('long-' + t.name, p._body([*history, p._user(t.prompt)], campaign.CAP, reuse=True), t)
               for t in campaign.tasks()[-6:]]
    return [('seed', seed, None), *repairs], answer


def long_manifest(fixtures):
    """Render seven bodies before the worker window; persist only identities and counts."""
    jobs, answer = _long_jobs(fixtures)
    result = []
    for name, body, _ in jobs:
        render, n = fixtures.measure(body)
        result.append(dict(name=name, request=digest(body), render=render, n=n, cap=body['max_tokens']))
    result[0]['answer'] = digest([answer, '', ''])
    _long_bindings(result, campaign.tasks()[-6:])
    return result


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _real(value, *, positive=False):
    return type(value) in (float, int) and 0 <= value < math.inf and (not positive or value > 0)


def _bindings(bindings, expected, minimum, context):
    need(isinstance(bindings, list) and len(bindings) == len(expected), 'wrong manifest size')
    for b, (name, cap) in zip(bindings, expected, strict=True):
        need(isinstance(b, dict) and b.get('name') == name and type(b.get('cap')) is int and b['cap'] == cap
             and type(b.get('n')) is int and minimum <= b['n'] <= context-cap
             and _sha(b.get('request')) and _sha(b.get('render')), 'invalid manifest binding')
    need(len({b['request'] for b in bindings}) == len(bindings) and
         len({b['render'] for b in bindings}) == len(bindings), 'duplicate manifest binding')


def _long_bindings(bindings, transfer):
    _bindings(bindings, [('seed', _SEED_CAP), *(('long-' + t.name, campaign.CAP) for t in transfer)],
              _CONTEXT_MIN, _WIDTH)
    n = bindings[0]['n']
    need(_sha(bindings[0].get('answer')) and n <= _SEED_TARGET+512 and all(b['n'] > n for b in bindings[1:]),
         'invalid cold seed or continuation width')


def _manifests(manifest, long_manifest, roster):
    _bindings(manifest, [('warm', 32), *((t.name, campaign.CAP) for t in roster), ('tool0', 192), ('tool1', 192)],
              1, 131072)
    _long_bindings(long_manifest, roster[-6:])


class _Rendered:
    """A pre-render for one body whose request digest has already been checked."""
    def __init__(self, binding):
        self.key = binding['render'], binding['n']

    def measure(self, _body):
        return self.key


def _send_long(chat, budget, name, body, binding, task):
    need(digest(body) == binding['request'] and body['max_tokens'] == binding['cap'] and
         body['cache_prompt'] is (task is not None) and body['strata_checkpoint'] is (task is None),
         'long request drift')
    reserve = campaign.checks(task)*campaign.CHECK_SECONDS if task is not None else 0
    need(budget() > (reserve if task is not None else _SEED_ADMISSION_S),
         'insufficient long request and grading time')
    sent = now()
    deadline = sent+REQUEST_S

    def check():
        remaining = min(budget()-reserve, deadline-now())
        need(remaining > 0, 'long request over deadline or grading reserve')
        return remaining

    raw = chat(body, check=check)
    check()
    render = campaign.validate(raw, body, _Rendered(binding))
    row = campaign.sample(name, body, raw, render)
    row.update(decode_s=raw['decode_s'], wall_decode_tps=raw['wall_decode_tps'])
    _receipt(row, binding, limit=REQUEST_S, long=True)
    if task is not None:
        need(budget() > reserve, 'late continuation grader admission')
        grading = now()
        verdict = campaign.grade(task, raw['content'])
        done = now()
        need(done-grading <= reserve, 'continuation grading exceeded reserve')
        budget()
        row.update(verified=verdict['verified'], primary=verdict['ok'], holdout=verdict['holdout'],
                   code=verdict['code'], verdict_s=done-sent)
        _verdict(row, task)
    return row


def measure(chat, budget, emit, slots, abort, *, fixtures, manifest, long_manifest):
    """Run the stock MTP short panel, then one cold seed and six sibling repairs."""
    _manifests(manifest, long_manifest, campaign.tasks())
    panel = mtp._measure(chat, budget, emit, slots, abort, fixtures=fixtures, manifest=manifest)
    budget()
    jobs, _ = _long_jobs(fixtures)
    started = now()
    long = []
    for (name, body, task), binding in zip(jobs, long_manifest, strict=True):
        row = _send_long(chat, budget, name, body, binding, task)
        long.append(row)
        emit(row)
    return dict(panel, seed=long[0], long=long[1:], long_wall_s=now()-started)


def rows(panel):
    """Reconstruct the successful worker's 31 ordered case records."""
    need(isinstance(panel, dict) and isinstance(panel.get('cases'), list) and len(panel['cases']) == 22
         and isinstance(panel.get('long'), list) and len(panel['long']) == 6 and
         all(k in panel for k in ('warm', 'tool', 'seed')), 'incomplete CTA panel')
    return [panel['warm'], *panel['cases'], panel['tool'], panel['seed'], *panel['long']]


def _drafts(native):
    return tuple(native.get(k) for k in _DRAFT_KEYS)


def _receipt(row, binding, *, limit, long=False):
    kind = binding['name']
    tool = kind == 'tool0'
    continuation = long and kind != 'seed'
    need(isinstance(row, dict) and _BASE_KEYS <= row.keys() and
         row['name'] == ('tool' if tool else kind) and row['request'] == binding['request'] and
         row['prompt'] == binding['render'] and row['n'] == binding['n'] and _sha(row['answer']) and
         row['finish'] == ('tool_calls' if tool else 'stop'), 'wrong case identity, answer or finish')
    n, out, cached, thought = (row[k] for k in ('n', 'out', 'cached', 'thought'))
    need(all(type(v) is int for v in (n, out, cached, thought)) and 0 < out <= binding['cap'] and thought == 0
         and (_REUSED_MIN <= cached < n if continuation else cached == 0), 'wrong output counts or cache coverage')
    if kind == 'seed':
        need(row['answer'] == binding['answer'], 'incorrect checkpoint seed answer')
    native = row['native']
    need(isinstance(native, dict) and _NATIVE_KEYS <= native.keys() <= _NATIVE_FIELDS
         and all(type(native[k]) is int for k in ('prompt_n', 'predicted_n', 'cache_n'))
         and (native['prompt_n'], native['predicted_n'], native['cache_n']) == (n-cached, out, cached)
         and _real(native['prompt_ms']) and _real(native['predicted_ms'], positive=True)
         and all(k not in native or _real(native[k], positive=(k == 'predicted_per_second')) for k in _RATE_KEYS),
         'invalid native work or timing evidence')
    offered, accepted = _drafts(native)
    auxiliary = kind in ('warm', 'tool0', 'seed')
    need((auxiliary and all(k not in native for k in _DRAFT_KEYS)) or
         (type(offered) is int and type(accepted) is int and 0 <= accepted <= min(offered, out)
          and (auxiliary or offered > 0)), 'incomplete or inconsistent native draft coverage')
    ttft, visible, reply = (row[k] for k in ('ttft_s', 'visible_ttft_s', 'reply_s'))
    need(_real(row['queue_s']) and row['queue_s'] == 0 and _real(ttft, positive=True) and
         _real(reply, positive=True) and ttft <= reply <= limit and
         ((tool and visible is None) or (_real(visible, positive=True) and ttft <= visible <= reply)),
         'invalid serial case timing')
    # The native intervals are elapsed within the same request; allow millisecond rounding.
    need(max(native['prompt_ms'], native['predicted_ms']) <= 1000*reply+1, 'native timing exceeds reply wall')
    if long:
        decode, rate = row.get('decode_s'), row.get('wall_decode_tps')
        need(_real(decode, positive=(out > 1)) and ttft+decode <= reply+1e-6 and
             (rate is None if out == 1 else _real(rate, positive=True) and
              math.isclose(rate, (out-1)/decode, rel_tol=1e-9)), 'invalid long decode timing')


def _verdict(row, task):
    need(_VERDICT_FIELDS <= row.keys(), 'missing case verdict')
    primary, holdout, verified, code = (row[k] for k in _VERDICT_KEYS)
    need(type(primary) is bool and type(verified) is bool and isinstance(code, str) and
         (type(holdout) is bool if campaign.checks(task) == 2 else holdout is None) and
         verified == (primary and holdout is not False) and
         (code == ('pass' if verified else 'holdout') if primary else code in FAILURES), 'invalid case verdict')
    need(_real(row['verdict_s'], positive=True) and row['reply_s'] <= row['verdict_s'], 'invalid verdict time')


def _validate(panel, manifest, long_manifest, roster):
    emitted = rows(panel)
    tasks = (None, *roster, None, None, *roster[-6:])
    limits = (WARM_S, *((WRITER_S,)*22), TOOL_S, *((REQUEST_S,)*7))
    for i, (row, binding, task, limit) in enumerate(zip(emitted, (*manifest[:24], *long_manifest), tasks, limits,
                                                        strict=True)):
        _receipt(row, binding, limit=limit, long=i >= 24)
        if task is not None:
            _verdict(row, task)
    tool_s, short_s, long_s = (panel.get(k) for k in ('tool_s', 'wall_s', 'long_wall_s'))
    need(all(_real(v, positive=True) for v in (tool_s, short_s, long_s)) and
         panel['tool']['reply_s'] <= tool_s <= short_s and
         sum(r['verdict_s'] for r in panel['cases'])+tool_s <= short_s+1e-6 and
         panel['seed']['reply_s']+sum(r['verdict_s'] for r in panel['long']) <= long_s+1e-6,
         'invalid serial panel wall times')
    return emitted


def _native_decode(rows):
    rate = 1000*sum(r['out'] for r in rows)/sum(r['native']['predicted_ms'] for r in rows)
    need(_real(rate, positive=True), 'invalid native decode rate')
    return rate


def _draft_summary(rows):
    offered, accepted = (sum(r['native'].get(k, 0) for r in rows) for k in _DRAFT_KEYS)
    return dict(offered=offered, accepted=accepted, fraction=accepted/offered if offered else None,
                evidence_rows=sum('draft_n' in r['native'] for r in rows))


def _aggregate(rows, wall_s):
    solved = [r['name'] for r in rows if r['verified']]
    return dict(solved=solved, verified=len(solved), wall_s=wall_s, verified_per_hour=3600*len(solved)/wall_s,
                **{key: campaign.summary(r[key] for r in rows) for key in ('ttft_s', 'reply_s', 'verdict_s')},
                native_decode_tps=_native_decode(rows), drafts=_draft_summary(rows),
                min_prompt=min(r['n'] for r in rows), min_reused=min(r['cached'] for r in rows))


def _changes(left, right, fields):
    return [a['name'] for a, b in zip(left, right, strict=True) if any(a.get(k) != b.get(k) for k in fields)]


def _auxiliary(row):
    return dict(reply_s=row['reply_s'], ttft_s=row['ttft_s'], native_decode_tps=_native_decode((row,)),
                prompt=row['n'], reused=row['cached'], generated=row['out'], drafts=_draft_summary((row,)))


def score(panels, manifest, long_manifest):
    """Qualify only matched evidence. Structurally invalid receipts are not comparisons."""
    roster = campaign.tasks()
    _manifests(manifest, long_manifest, roster)
    need(isinstance(panels, dict) and set(panels) == set(ORDER), 'missing or unexpected CTA arm')
    emitted = {label: _validate(panels[label], manifest, long_manifest, roster) for label in ORDER}
    arms, reasons = {}, []
    for label in ORDER:
        panel = panels[label]
        short, long = panel['cases'], panel['long']
        arm = dict(short=_aggregate(short, panel['wall_s']), long=_aggregate(long, panel['long_wall_s']),
                   warm=_auxiliary(panel['warm']), tool=_auxiliary(panel['tool']), seed=_auxiliary(panel['seed']),
                   drafts=_draft_summary(emitted[label]))
        arm['answer_differences'] = {
            stock: dict(short=_changes(short, panels[stock]['cases'], ('answer',)),
                        long=_changes(long, panels[stock]['long'], ('answer',)),
                        auxiliary=_changes((panel['warm'], panel['tool'], panel['seed']),
                                           (panels[stock]['warm'], panels[stock]['tool'], panels[stock]['seed']),
                                           ('answer',)))
            for stock in _STOCK}
        arms[label] = arm

    stable = True
    for label in ORDER[1:]:
        left, right = emitted['A1'], emitted[label]
        changed = _changes(left, right, ('answer', 'out', 'cached', *_VERDICT_KEYS))
        drafts = [a['name'] for a, b in zip(left, right, strict=True) if _drafts(a['native']) != _drafts(b['native'])]
        arms[label].update(changed_from_a1=changed, draft_changes_from_a1=drafts)
        if changed or drafts:
            stable = False
            reasons.append(f'{label}: ' + ('stock output/work drift' if label == 'A2' else 'changed output or work') +
                           (' (native drafts differ)' if drafts else ''))
    arms['A1'].update(changed_from_a1=[], draft_changes_from_a1=[])

    contrasts = {}
    for label in _TRIAL:
        contrast = campaign.compare([panels[k] for k in ('A1', label, 'A2')])
        contrast['short_passed'] = contrast['passed']
        secondary = []
        for group in ('short', 'long'):
            trial = arms[label][group]
            controls = [arms[stock][group] for stock in _STOCK]
            old = set().union(*(r['solved'] for r in controls))
            lost = sorted(old-set(trial['solved']))
            contrast[group+'_lost'] = lost
            if lost or not trial['verified'] or not all(r['verified'] for r in controls):
                secondary.append(f'{group} solve loss or missing verified coverage')
            if trial['native_decode_tps'] < .97*max(r['native_decode_tps'] for r in controls):
                secondary.append(f'{group} native decode regression')
            for field in (('reply_s', 'ttft_s') if group == 'long' else ('reply_s',)):
                if trial[field]['median'] > 1.03*min(r[field]['median'] for r in controls):
                    secondary.append(f'{group} median {field} regression')
        if arms[label]['seed']['ttft_s'] > 1.03*min(arms[stock]['seed']['ttft_s'] for stock in _STOCK):
            secondary.append('cold seed TTFT regression')
        if not stable:
            secondary.append('unstable bracket evidence; rates are descriptive only')
        contrast['reasons'].extend(secondary)
        contrast['passed'] = not contrast['reasons']
        contrasts[label] = contrast
        reasons.extend(f'{label}: {reason}' for reason in contrast['reasons'])
    return dict(passed=not reasons, stable=stable, reasons=reasons, arms=arms, contrasts=contrasts)
