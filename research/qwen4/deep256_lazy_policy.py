"""One direct attempt, then at most one independent repository writer."""
from sys import float_info

from deep256_panel import CONTEXT, need


def needs_fallback(primary):
    """The only routing input is the direct writer's public check."""
    need(type(primary) is bool, 'invalid primary check')
    return not primary


def _seconds(value):
    need(type(value) in (int, float) and 0 < value <= float_info.max, 'invalid elapsed time')
    return value


def _tokens(call):
    n, cached, out = (call.get(k) for k in ('n', 'cached', 'out'))
    need(all(type(v) is int for v in (n, cached, out)) and 0 <= cached < n <= CONTEXT - 768
         and 0 < out <= 768, 'invalid writer counts')
    return n - cached


def project(full_row, direct_case, hidden=None):
    """Compare matched observations before accounting for panel overheads."""
    need(isinstance(full_row, dict) and isinstance(direct_case, dict) and full_row.get('mode') == 'direct'
         and isinstance(full_row.get('name'), str) and full_row['name']
         and full_row['name'] == direct_case.get('name'), 'unmatched writers')
    fallback = needs_fallback(direct_case.get('primary'))
    holdout = direct_case.get('holdout')
    need(direct_case.get('finish') == 'stop' and 'holdout' in direct_case
         and (holdout is None if hidden is None else type(holdout) is bool)
         and direct_case.get('verified') is (not fallback and holdout is not False), 'invalid direct verdict')
    _tokens(direct_case)
    routed_s = _seconds(direct_case.get('verdict_s'))

    calls, checks = full_row.get('calls'), full_row.get('checks')
    need(isinstance(calls, list) and isinstance(checks, list) and 1 <= len(calls) == len(checks) <= 2
         and (hidden is None or isinstance(hidden, list) and len(hidden) == len(calls)), 'invalid attempt count')
    baseline_s = _seconds(full_row.get('seconds'))
    baseline_tokens = 0
    retry_s = 0
    for i, (call, check) in enumerate(zip(calls, checks, strict=True)):
        need(isinstance(call, dict) and call.get('role') == ('retry' if i else 'writer')
             and call.get('end') == 'stop' and call.get('cap') == 768
             and isinstance(check, dict) and type(check.get('ok')) is bool, 'invalid repository attempt')
        baseline_tokens += _tokens(call)
        elapsed = _seconds(call.get('seconds')) + _seconds(check.get('seconds'))
        if i == 0:
            need(check['ok'] is (len(calls) == 1), 'retry inconsistent with public check')
            writer_s = elapsed
        else:
            retry_s = elapsed
        if hidden is not None:
            probe = hidden[i]
            need(isinstance(probe, dict) and type(probe.get('ok')) is bool and isinstance(call.get('answer'), str)
                 and call['answer'] and probe.get('answer') == call['answer'], 'unmatched holdout')

    # Keep row overhead, discarding only the feedback-conditioned request and its check.
    need(retry_s < baseline_s and writer_s + retry_s <= baseline_s, 'attempts exceed row time')
    routed_tokens = direct_case['n']
    if fallback:
        routed_s = _seconds(routed_s + (baseline_s - retry_s))
        routed_tokens += calls[0]['n']

    def verified(i):
        return checks[i]['ok'] and (hidden is None or hidden[i]['ok'])

    return dict(baseline_s=baseline_s, routed_s=routed_s, baseline_tokens=baseline_tokens,
                routed_tokens=routed_tokens, baseline_ok=verified(-1),
                routed_ok=verified(0) if fallback else direct_case['verified'], fallback=fallback)
