"""Offline feedback routing on one sealed, interrupted effort journal."""
from itertools import chain, zip_longest
import re
from sys import float_info

import deep256_campaign_effort as effort
from deep256_panel import digest, need

CAP = effort.c.CAP
_SAMPLE = frozenset(('name', 'prompt', 'request', 'answer', 'finish', 'n', 'out', 'cached', 'native',
                     'thought', *effort.TIMINGS[:-1]))
_VERDICT = ('primary_ok', 'holdout', 'verified', 'code')
_CASE = _SAMPLE | {'event', 'cap', 'verdict_s', *_VERDICT}
_WRITER = _CASE | {'feedback'}
_RETRY = _CASE | {'policy', 'parent', 'feedback', 'visible', 'roster'}
_NATIVE = frozenset((*effort.COUNTS, 'prompt_ms', 'predicted_ms', 'prompt_per_second', 'predicted_per_second'))
_FAILURE_CODES = ('format', 'mismatch', *effort.repairs.FAILURES)
_HASH = re.compile(r'[0-9a-f]{64}')


def _fields(row, keys):
    need(isinstance(row, dict) and row.keys() - {'at'} == keys, 'unexpected effort journal fields')


def _number(value):
    return type(value) in (int, float) and 0 <= value <= float_info.max


def _sample(row, *, tool=False, low=False):
    need(all(isinstance(row[k], str) and _HASH.fullmatch(row[k]) for k in ('prompt', 'request', 'answer')),
         'invalid effort sample digest')
    native = row['native']
    need(isinstance(native, dict) and native.keys() <= _NATIVE and
         all(_number(v) for v in native.values()) and all(
             type(native[k]) is int for k in effort.COUNTS if k in native) and
         ('draft_n' in native) == ('draft_n_accepted' in native) and
         native.get('draft_n_accepted', 0) <= native.get('draft_n', 0), 'invalid effort native timing or count')
    need(row['cached'] == 0 and type(row['queue_s']) in (int, float) and row['queue_s'] == 0,
         'unexpected effort reuse or queueing')
    first, visible, reply = (row[k] for k in ('ttft_s', 'visible_ttft_s', 'reply_s'))
    need(_number(first) and _number(reply) and 0 < first <= reply and
         (tool if visible is None else _number(visible) and first <= visible <= reply and
          (tool or low or first == visible)), 'invalid effort stream timing')


def _case(row, required, *, low=False):
    _sample(row, low=low)
    need(_number(row['verdict_s']), 'invalid effort verdict duration')
    effort._valid_case(row, low=low)
    need((row['holdout'] is not None) == required and
         (row['code'] == ('pass' if row['verified'] else 'holdout') if row['primary_ok'] else
          row['code'] in _FAILURE_CODES), 'invalid effort primary or holdout code')


def _journal(rows, spec):
    names = spec['task_ids']
    need(isinstance(rows, list) and len(rows) >= 25 and len(names) == len(set(names)) == 22 and
         names == [entry['name'] for entry in spec['entries']], 'invalid effort journal or task roster')

    warm = rows[0]
    _fields(warm, _SAMPLE)
    _sample(warm)
    effort._valid_counts(warm | {'cap': 32}, 32, 'stop')
    # The effort spec freezes no warm render and the journal keeps no text. The
    # authenticated source attests the live exact-content gate for warm and tool.
    need(warm['name'] == 'warm' and warm['request'] == digest(effort.c.off('Reply with exactly OK.', 32)),
         'unexpected effort warm-up')

    writers = rows[1:23]
    for i, (row, entry) in enumerate(zip(writers, spec['entries'], strict=True)):
        _fields(row, _WRITER)
        need(row['event'] == 'writer' and row['name'] == entry['name'], 'unmatched effort writer order')
        _case(row, entry['checks'] == 2)
        effort._match(row, entry['writer'])
        feedback = row['feedback']
        if row['primary_ok']:
            need(feedback is None, 'feedback on primary pass')
        elif i >= 16:
            need(feedback == 'neutral', 'unexpected transfer feedback')
        else:
            need(isinstance(feedback, str) and feedback in effort.FEEDBACK and
                 row['code'] == ('format' if feedback in ('short', 'utf8') else feedback),
                 'unmatched original primary feedback')

    sealed = effort._seal('writer1', writers)
    _fields(rows[23], sealed.keys())
    need(all(rows[23][k] == v for k, v in sealed.items()), 'invalid sealed effort failure roster')
    tool = rows[24]
    _fields(tool, _SAMPLE | {'event', 'cap', 'seconds'})
    _sample(tool, tool=True)
    effort._valid_counts(tool, 192, 'tool_calls')
    effort._match(tool, spec['tool'])
    need(tool['event'] == tool['name'] == 'tool' and
         _number(tool['seconds']) and tool['reply_s'] <= tool['seconds'], 'invalid effort tool receipt')

    failures = sealed['failures']
    n = len(failures)
    need(25 + 2*n < len(rows) < 25 + 3*n, 'expected full A1/B and a strict nonempty A2 prefix')
    entries = {entry['name']: entry for entry in spec['entries']}
    sweeps = {label: rows[25+i*n:25+(i+1)*n] for i, label in enumerate(effort.SWEEPS)}
    for label, sweep in sweeps.items():
        low = label == 'B'
        for row, failure in zip(sweep, failures):  # A2 stops at the last verified row, not a terminal marker.
            _fields(row, _RETRY)
            need(row['event'] == 'retry', 'unexpected effort retry event')
            _case(row, entries[failure['name']]['checks'] == 2, low=low)
            effort._lineage(row, failure, sealed['seal'], label)
            variant = entries[failure['name']]['retries'][failure['feedback']]
            need(row['visible'] == variant['visible'], 'unbound visible retry message')
            effort._match(row, variant['low' if low else 'off'])
    return writers, failures, sweeps


def _bounds(minimum, maximum):
    return dict(min=minimum, max=maximum)


def _policy(selected, low, names, first_pass):
    """All unknowns are missing selected off rows, never uncharged attempts."""
    recovered, unknown = [], []
    losses, gains, possible_losses, possible_gains = [], [], [], []
    observed_tokens = thoughts = base_tokens = base_recoveries = 0
    service = 0.0
    for row, baseline in zip_longest(selected, low):
        name = baseline['name']
        base_tokens += baseline['out']
        base_recoveries += baseline['verified']
        if row is None:
            unknown.append(name)
            (possible_losses if baseline['verified'] else possible_gains).append(name)
            continue
        observed_tokens += row['out']
        thoughts += row['thought']
        service += row['verdict_s']
        if row['verified']:
            recovered.append(name)
            if not baseline['verified']:
                gains.append(name)
                possible_gains.append(name)
        elif baseline['verified']:
            losses.append(name)
            possible_losses.append(name)
    need(_number(service), 'invalid effort aggregate service time')
    minimum, maximum = observed_tokens + len(unknown), observed_tokens + CAP*len(unknown)
    lower, upper = len(recovered), len(recovered) + len(unknown)
    solved = set(chain(first_pass, recovered))
    return dict(observed_retry_output_tokens=observed_tokens, retry_output_tokens=_bounds(minimum, maximum),
                retry_thought_tokens=thoughts, verified_recoveries=_bounds(lower, upper), recovered=recovered,
                solved=[name for name in names if name in solved], unknown=unknown,
                verdict_service_seconds=None if unknown else service,
                output_tokens_saved_vs_low=_bounds(base_tokens-maximum, base_tokens-minimum),
                verified_delta_vs_low=_bounds(lower-base_recoveries, upper-base_recoveries),
                losses_vs_low=dict(certain=losses, possible=possible_losses),
                gains_vs_low=dict(certain=gains, possible=possible_gains))


def _a2_prefix(a1, a2):
    observed = [row['name'] for row in a2]
    missing = [row['name'] for row in a1[len(a2):]]
    drift = dict(answer=[], verdict=[], counts=[])
    for left, right in zip(a1, a2):
        name = left['name']
        if left['answer'] != right['answer']:
            drift['answer'].append(name)
        if any(left[k] != right[k] for k in _VERDICT):
            drift['verdict'].append(name)
        if (any(left[k] != right[k] for k in ('n', 'out', 'cached', 'thought')) or
                any(left['native'].get(k) != right['native'].get(k) for k in effort.COUNTS)):
            drift['counts'].append(name)
    return dict(observed=observed, missing=missing, first_missing=missing[0], **drift)


def analyze(rows, spec):
    """Score paired retries; solved/recovered are known and possible includes certain.

    Output counts include reasoning. Service sums selected retry durations only;
    it is not elapsed wall time. Sensitivity ranges assume nothing about missing
    off outcomes beyond 1..CAP output tokens and 0..1 verified solve each.
    """
    writers, failures, sweeps = _journal(rows, spec)
    names = spec['task_ids']
    first_pass = [row['name'] for row in writers if row['verified']]
    opportunities = dict(low=[], off=[])
    for failure in failures:
        opportunities[effort.retry_route(failure['feedback'])].append(failure['name'])
    selected_low = set(opportunities['low'])
    a1, low, a2 = (sweeps[label] for label in effort.SWEEPS)
    all_low = _policy(low, low, names, first_pass)
    all_off, routed = {}, {}
    for label, off in (('A1', a1), ('A2', a2)):
        all_off[label] = _policy(off, low, names, first_pass)
        selected = (b if b['name'] in selected_low else a for a, b in zip_longest(off, low))
        routed[label] = _policy(selected, low, names, first_pass)
    screen = all(opportunities.values()) and all(
        not view['unknown'] and not view['losses_vs_low']['possible'] and
        10*view['output_tokens_saved_vs_low']['min'] >= all_low['observed_retry_output_tokens']
        for view in routed.values())
    return dict(opportunities=opportunities, opportunity_counts={k: len(v) for k, v in opportunities.items()},
                first_pass=first_pass, all_low=all_low, all_off=all_off, routed=routed,
                a2_prefix=_a2_prefix(a1, a2), screen=screen)
