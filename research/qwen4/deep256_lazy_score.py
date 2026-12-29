"""Frozen direct × eager observations, never a pooled or live serving rate."""
import math

from deep256_lazy_policy import project
from deep256_panel import need

_ARMS = ('A1', 'A2')
_GROUPS = {'repairs': slice(0, 16), 'transfer': slice(16, 22)}


def _seconds(value):
    need(type(value) in (float, int) and 0 < value < math.inf, 'invalid elapsed time')
    return value


def _residual(wall, rows, field):
    remainder = _seconds(wall) - sum(_seconds(row.get(field)) for row in rows)
    need(remainder >= 0, 'work exceeds panel time')
    return remainder


def _totals(solved, seconds, tokens):
    rate = 3600 * len(solved) / _seconds(seconds)
    need(math.isfinite(rate), 'invalid verified rate')
    return dict(solved=len(solved), seconds=seconds, tokens=tokens, verified_per_hour=rate)


def _repository(full, direct, group, span, overhead):
    stock, direct_only, pairs = {}, {}, {}
    required = set()
    for f in _ARMS:
        panel = full[f][group]
        rows = panel['rows']
        wall = panel['summary'].get('seconds')
        residual = _residual(wall, rows, 'seconds')
        for d in _ARMS:
            cases = direct[d]['cases'][span]
            work = [project(row, case, full[f]['holdouts'].get(row['name']))
                    for row, case in zip(rows, cases, strict=True)]
            if f not in stock:
                solved = {r['name'] for r, w in zip(rows, work) if w['baseline_ok']}
                required.update(solved)
                stock[f] = dict(_totals(solved, wall, sum(w['baseline_tokens'] for w in work)),
                                residual_s=residual)
            if d not in direct_only:
                solved = {c['name'] for c in cases if c['verified']}
                cost = overhead[d] + sum(c['verdict_s'] for c in cases)
                direct_only[d] = (solved, dict(_totals(solved, cost, sum(c['n'] for c in cases)),
                                               unassigned_s=overhead[d]))
            solved = {r['name'] for r, w in zip(rows, work) if w['routed_ok']}
            fallbacks = sum(w['fallback'] for w in work)
            extra = residual if fallbacks else 0
            cost = overhead[d] + extra + sum(w['routed_s'] for w in work)
            totals = _totals(solved, cost, sum(w['routed_tokens'] for w in work))
            pairs[f'direct_{d}_full_{f}'] = (solved, dict(totals, fallbacks=fallbacks, full_residual_s=extra,
                                                          rescues=len(solved - direct_only[d][0])))

    # The highest solve rate and lowest token bill need not be the same arm.
    best = max(stock.values(), key=lambda item: item['verified_per_hour'])
    fewest = min(item['tokens'] for item in stock.values())
    need(best['verified_per_hour'] > 0 and fewest > 0, 'no usable eager comparison')
    for observations in (direct_only, pairs):
        for label, (solved, item) in observations.items():
            item.update(losses=len(required - solved), gains=len(solved - required))
            observations[label] = item
    for item in pairs.values():
        # Compare before rounding either hourly rate, including equality at the gate.
        projected = item['solved'] * best['seconds']
        reference = best['solved'] * item['seconds']
        gain = (projected - reference) / reference
        need(math.isfinite(gain) and math.isfinite(11 * reference), 'invalid rate comparison')
        gates = dict(no_loss=item['losses'] == 0, tokens=4 * item['tokens'] <= 3 * fewest,
                     rate=10 * projected >= 11 * reference)
        item.update(token_saving=1 - item['tokens'] / fewest, rate_gain=gain,
                    gates=gates, advance=all(gates.values()))
        if item['losses']:
            # Total additional budget at the registered gates if exactly the missing solves return.
            target_s = 3600 * (item['solved'] + item['losses']) / best['verified_per_hour'] / 1.10
            need(math.isfinite(target_s), 'invalid recovery budget')
            item.update(recovery_budget_s=target_s - item['seconds'],
                        recovery_budget_tokens=3 * fewest // 4 - item['tokens'])
    ranges = {}
    for key in ('solved', 'losses', 'gains', 'seconds', 'tokens', 'rate_gain', 'token_saving'):
        values = [item[key] for item in pairs.values()]
        ranges[key] = [min(values), max(values)]
    return dict(stock=stock, stock_union_solved=len(required), best_stock_verified_per_hour=best['verified_per_hour'],
                min_stock_tokens=fewest, direct_only=direct_only, pairs=pairs, ranges=ranges,
                advance=all(item['advance'] for item in pairs.values()))


def score(bundle):
    full, direct = bundle['full'], bundle['direct']
    need(full.keys() == direct.keys() == set(_ARMS), 'incomplete stock arms')
    # The authenticated short manifest brackets all writers with warm and two tool entries.
    order = [c.get('name') for c in bundle['direct_plan']['cases'][1:-2]]
    need(len(order) == len(set(order)) == 22 and all(type(n) is str and n for n in order), 'invalid writer roster')
    overhead = {}
    for arm in _ARMS:
        panel = direct[arm]
        cases = panel.get('cases')
        need(type(cases) is list and [c.get('name') for c in cases] == order, 'unpaired direct writers')
        hidden = {c['name'] for c in cases if c['holdout'] is not None}
        need(full[arm]['holdouts'].keys() == hidden and hidden <= set(order[:16]), 'unpaired holdouts')
        for group, span in _GROUPS.items():
            rows = full[arm][group].get('rows')
            need(type(rows) is list and [r.get('name') for r in rows] == order[span], 'unpaired eager writers')
        # Pay all unassigned short time in each independent projection, never the terminal tool.
        wall = _seconds(panel.get('wall_s')) - _seconds(panel.get('tool_s'))
        overhead[arm] = _residual(wall, cases, 'verdict_s')
    repositories = {group: _repository(full, direct, group, span, overhead) for group, span in _GROUPS.items()}
    return dict(advance=all(r['advance'] for r in repositories.values()), repositories=repositories)
