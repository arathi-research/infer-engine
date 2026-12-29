"""Score the short-only full-backing bracket after authenticated worker handback."""
from collections import Counter
from math import fsum
from statistics import median

import deep256_campaign as campaign
from deep256_campaign_overlap import TOOL_S, WARM_S, WRITER_S
import deep256_cta_panel as cta
from deep256_panel import digest, need

ORDER = ('A1', 'B1', 'B2', 'A2')
_STOCK = ('A1', 'A2')
_TRIAL = ('B1', 'B2')
_GROUPS = {'repairs': slice(0, 16), 'transfer': slice(16, 22)}
_WORK_KEYS = ('name', 'request', 'prompt', 'finish', 'n', 'out', 'cached', 'thought')


def rows(saved):
    """Return the physical worker order used by the sealed case journal."""
    need(isinstance(saved, dict) and saved.keys() == {'warm', 'cases', 'tool', 'tool_s', 'wall_s'}
         and isinstance(saved['cases'], list) and len(saved['cases']) == 22, 'incomplete arena panel')
    return [saved['warm'], *saved['cases'], saved['tool']]


def _bindings(cases, roster):
    # The second registered tool prompt belongs to the common manifest but is never sent here.
    jobs = [('warm', campaign.off('Reply with exactly OK.', 32))]
    jobs.extend((task.name, campaign.off(task.prompt)) for task in roster)
    jobs.extend((f'tool{i}', campaign.tool_body(i)) for i in range(2))
    cta._bindings(cases, [(name, body['max_tokens']) for name, body in jobs], 1, 131072)
    need(all(binding['request'] == digest(body) for binding, (_, body) in zip(cases, jobs, strict=True)),
         'unmatched arena requests')


def _validate(saved, cases, roster):
    emitted = rows(saved)
    jobs = (None, *roster, None)
    limits = (WARM_S, *(WRITER_S for _ in roster), TOOL_S)
    for row, binding, task, limit in zip(emitted, cases[:-1], jobs, limits, strict=True):
        expected = cta._BASE_KEYS if task is None else cta._BASE_KEYS | cta._VERDICT_FIELDS
        need(isinstance(row, dict) and row.keys() == expected, 'invalid arena case fields')
        cta._receipt(row, binding, limit=limit)
        if task is not None:
            cta._verdict(row, task)
    tool, wall = saved['tool_s'], saved['wall_s']
    need(cta._real(tool, positive=True) and cta._real(wall, positive=True)
         and saved['tool']['reply_s'] <= tool < wall and
         sum(row['verdict_s'] for row in saved['cases']) + tool <= wall + 1e-6,
         'invalid arena panel wall times')
    return emitted


def validate(saved, cases):
    """Check a complete, uncached worker receipt against the frozen short panel."""
    roster = campaign.tasks()
    _bindings(cases, roster)
    _validate(saved, cases, roster)


def _work(records):
    return dict(calls=len(records), prompt=sum(r['n'] for r in records), generated=sum(r['out'] for r in records),
                drafts=dict(offered=sum(r['native'].get('draft_n', 0) for r in records),
                            accepted=sum(r['native'].get('draft_n_accepted', 0) for r in records),
                            evidence_rows=sum('draft_n' in r['native'] for r in records)))


def _counts(records):
    return dict(_work(records), primary=sum(r['primary'] for r in records),
                holdout_checks=sum(r['holdout'] is not None for r in records),
                holdout_passes=sum(r['holdout'] is True for r in records), verified=sum(r['verified'] for r in records),
                failures=dict(Counter(r['code'] for r in records if not r['verified'])))


def _parity(stock, trial):
    answers = grades = work = drafts = lost = gained = 0
    for a, b in zip(stock, trial, strict=True):
        answers += a['answer'] != b['answer']
        grades += any(a.get(k) != b.get(k) for k in cta._VERDICT_KEYS)
        work += any(a[k] != b[k] for k in _WORK_KEYS)
        drafts += cta._drafts(a['native']) != cta._drafts(b['native'])
        solved_a, solved_b = a.get('verified', False), b.get('verified', False)
        lost += solved_a and not solved_b
        gained += solved_b and not solved_a
    return dict(matched=not (answers or grades or work or drafts), answer_changes=answers, grade_changes=grades,
                work_changes=work, draft_changes=drafts, lost_solves=lost, gained_solves=gained)


def _ttft(records):
    return dict(median_ttft_s=median(r['ttft_s'] for r in records),
                median_visible_ttft_s=median(r['visible_ttft_s'] for r in records))


def _time(summary, saved, startup):
    writers = saved['cases']
    writer_wall = saved['wall_s'] - saved['tool_s']
    verdict = fsum(r['verdict_s'] for r in writers)
    summary.update(startup_s=startup, tool_s=saved['tool_s'], wall_s=saved['wall_s'], writer_wall_s=writer_wall,
                   writer_overhead_s=max(0., writer_wall-verdict))
    summary['writers'].update(_ttft(writers), verdict_s=verdict,
                              verified_per_hour=3600*summary['writers']['verified']/writer_wall,
                              native_decode_tps=cta._native_decode(writers))
    for name, group in _GROUPS.items():
        records = writers[group]
        results = summary['groups'][name]
        elapsed = fsum(r['verdict_s'] for r in records)
        # Only the sum of send-through-verdict intervals was measured per stratum.
        # Do not apportion inter-request overhead, startup, warm or the tool to either stratum.
        results.update(_ttft(records), verdict_s=elapsed, verified_per_hour=3600*results['verified']/elapsed,
                       native_decode_tps=cta._native_decode(records))
    for name in ('warm', 'tool'):
        row = saved[name]
        summary[name].update(reply_s=row['reply_s'], ttft_s=row['ttft_s'],
                             native_decode_tps=cta._native_decode((row,)))


def _contrast(records, candidate_rate, fastest, drift):
    blocks = [tuple((int(r['verified']), r['verdict_s']) for r in triple)
              for triple in zip(*records, strict=True)]
    interval = campaign.bootstrap(blocks)
    ratio = candidate_rate/fastest if fastest else None
    gates = dict(rate_gain=ratio is not None and ratio >= 1.05,
                 above_drift=ratio is not None and drift is not None and ratio > drift,
                 paired_lower_above_one=interval[0] is not None and interval[0] > 1.)
    return dict(ratio=ratio, ci95=interval, gates=gates, passed=all(gates.values()))


def score(arms, cases, startup, *, timing: bool):
    """Require exact parity and both paired rate wins; timing authority comes from the caller.

    The native decode rates describe engine-generated tokens, not verified writer throughput.
    When timing is not authorized, validate receipts but return only counts and parity.
    """
    labels = set(ORDER)
    need(isinstance(arms, dict) and arms.keys() == labels and isinstance(startup, dict) and startup.keys() == labels
         and type(timing) is bool, 'invalid arena bracket')
    roster = campaign.tasks()
    _bindings(cases, roster)
    emitted = {label: _validate(arms[label], cases, roster) for label in ORDER}
    summaries = {}
    for label in ORDER:
        saved = arms[label]
        writers = saved['cases']
        summaries[label] = dict(warm=_work((saved['warm'],)), tool=_work((saved['tool'],)), writers=_counts(writers),
                                groups={name: _counts(writers[group]) for name, group in _GROUPS.items()})

    stock_parity = _parity(emitted['A1'], emitted['A2'])
    contrasts = {label: dict(parity={stock: _parity(emitted[stock], emitted[label]) for stock in _STOCK}, passed=False)
                 for label in _TRIAL}
    reasons = []
    if not stock_parity['matched']:
        reasons.append('stock output, grade or work drift')
    for label, result in contrasts.items():
        if not all(p['matched'] for p in result['parity'].values()):
            reasons.append(f'{label}: output, grade or work identity changed')
    parity = not reasons
    authorized = timing and parity
    result = dict(passed=False, parity=parity, timing=authorized, arms=summaries, stock_parity=stock_parity,
                  contrasts=contrasts, reasons=reasons)
    if not timing:
        reasons.append('timing not authorized')
    if not authorized:
        return result

    need(all(cta._real(startup[label], positive=True) for label in ORDER), 'invalid arena startup timing')
    for label in ORDER:
        _time(summaries[label], arms[label], startup[label])
    drift = {}
    for name in _GROUPS:
        a, b = (summaries[label]['groups'][name]['verified_per_hour'] for label in _STOCK)
        fastest, slowest = max(a, b), min(a, b)
        drift[name] = dict(faster_stock_per_hour=fastest, slower_stock_per_hour=slowest,
                           ratio=fastest/slowest if slowest else None)
    fastest_ttft = min(summaries[label]['writers']['median_ttft_s'] for label in _STOCK)
    fastest_startup = min(startup[label] for label in _STOCK)
    result['stock_drift'] = dict(groups=drift, faster_median_ttft_s=fastest_ttft, faster_startup_s=fastest_startup)
    for label in _TRIAL:
        groups = {}
        for name, group in _GROUPS.items():
            records = [arms[k]['cases'][group] for k in ('A1', label, 'A2')]
            groups[name] = _contrast(records, summaries[label]['groups'][name]['verified_per_hour'],
                                     drift[name]['faster_stock_per_hour'], drift[name]['ratio'])
            if not groups[name]['passed']:
                reasons.append(f'{label}: {name} gain, drift or uncertainty gate failed')
        med = summaries[label]['writers']['median_ttft_s']
        gates = dict(ttft=med <= 1.03*fastest_ttft, startup=startup[label] <= 1.03*fastest_startup)
        for name, passed in gates.items():
            if not passed:
                reasons.append(f'{label}: {name} regressed')
        contrasts[label].update(groups=groups, gates=gates,
                                passed=all(gates.values()) and all(group['passed'] for group in groups.values()))
    result['passed'] = all(contrast['passed'] for contrast in contrasts.values())
    return result
