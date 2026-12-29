"""Fixed-response sensitivity to a short-first retry budget; no serving claim."""
import re
from pathlib import Path

from deep256_hard_score import calls
from deep256_panel import need

_STARTS = ('S1', 'S2')
_DOMAINS = ('dispatch', 'settlement')
_POLICIES = ('eager', 'fresh', 'insured')
_REVISION_HEADROOM = 1536


def _pristine(arms):
    first, second = (arms[label] for label in _STARTS)
    need(bool(first) and first.keys() == second.keys(), 'budget frontier task roster drift')
    costs = {}
    for name, task in first.items():
        pair = task['full']['n'], task['short']['n']
        other = second[name]['full']['n'], second[name]['short']['n']
        need(all(type(n) is int and n > 0 for n in (*pair, *other)) and pair == other,
             'budget frontier pristine input cost drift')
        costs[name] = pair
    return costs


def _saves_quarter(prompt, eager_first):
    return 4 * prompt <= 3 * eager_first


def _work(charged, final, prompt):
    return dict(calls=len(charged), prompt=prompt, output=sum(row['out'] for row in charged),
                verified=sum(row['verified'] for row in final.values()),
                primary=sum(row['primary'] for row in final.values()),
                independent=sum(row['holdout'] is True for row in final.values()),
                hidden_only=sum(row['primary'] and row['holdout'] is False for row in final.values()))


def _view(paths):
    final = {name: rows[-1] for name, rows in paths.items()}
    charged = [row for rows in paths.values() for row in rows]
    return _work(charged, final, sum(row['n'] for row in charged)), final


def _compare(control, trial):
    base, old = control
    summary, new = trial
    need(old.keys() == new.keys(), 'budget frontier outcome roster drift')
    lost = gained = primary = holdout = answers = 0
    for name, before in old.items():
        after = new[name]
        lost += before['verified'] and not after['verified']
        gained += not before['verified'] and after['verified']
        primary += before['primary'] != after['primary']
        holdout += before['holdout'] != after['holdout']
        answers += before['answer'] != after['answer']
    return dict(lost=lost, gained=gained, primary_changed=primary, independent_changed=holdout,
                answers_changed=answers, prompt_delta=summary['prompt'] - base['prompt'])


def _replay(tasks, order, costs, eager_first):
    remaining_short = sum(costs[name][1] for name in order)
    spent = admitted = breaches = excess = 0
    final, charged, denied = {}, [], set()
    for name in order:
        full, short = costs[name]
        remaining_short -= short
        task = tasks[name]
        row = task['short']
        charged.append(row)
        spent += short
        if not row['primary']:
            row = task['fresh_full']
            charged.append(row)
            spent += row['n']
            if not row['primary']:
                bound = full + _REVISION_HEADROOM
                # The only optional call. Do not fetch its result or cost until admitted.
                if _saves_quarter(spent + remaining_short + bound, eager_first):
                    admitted += 1
                    row = task['fresh_retry']
                    charged.append(row)
                    spent += row['n']
                    if row['n'] > bound:
                        breaches += 1
                        excess += row['n'] - bound
                else:
                    denied.add(name)
        final[name] = row
    summary = _work(charged, final, spent)
    summary.update(revisions_admitted=admitted, routes_influenced=len(denied),
                   ceiling_breaches=breaches, ceiling_excess_prompt=excess)
    return (summary, final), denied


def _against(stocks, trial):
    return {label: _compare(stock, trial) for label, stock in stocks.items()}


def _rotations(tasks, costs, eager_first, stocks, policies):
    names = tuple(tasks)
    orders, influenced = [], set()
    for shift in range(len(names)):
        trial, denied = _replay(tasks, names[shift:] + names[:shift], costs, eager_first)
        influenced.update(denied)
        summary = trial[0]
        against = _against(stocks, trial)
        saves = _saves_quarter(summary['prompt'], eager_first)
        orders.append(dict(shift=shift, budget=summary, against_eager=against,
                           against_fresh=_compare(policies['fresh'], trial),
                           against_insured=_compare(policies['insured'], trial),
                           prompt_saving_vs_eager_first=1 - summary['prompt'] / eager_first,
                           saves_quarter=saves,
                           passed=saves and not summary['ceiling_breaches']
                           and all(not cmp['lost'] for cmp in against.values())))
    return orders, influenced


def _policies(arms):
    return {label: {policy: _view({name: calls(task, policy) for name, task in tasks.items()})
                    for policy in _POLICIES}
            for label, tasks in arms.items()}


def _fixed(views, stocks):
    return {policy: dict(work=view[0], against_eager=_against(stocks, view))
            for policy, view in views.items()}


def _observed_ceiling(tasks, costs):
    breaches = prompt = excess = 0
    for name, task in tasks.items():
        if 'fresh_retry' in task:
            charge = task['fresh_retry']['n']
            over = charge - costs[name][0] - _REVISION_HEADROOM
            if over > 0:
                breaches += 1
                prompt += charge
                excess += over
    return dict(breaches=breaches, breached_prompt=prompt, excess_prompt=excess)


def _domain(arms):
    costs = _pristine(arms)
    eager_first = sum(full for full, _ in costs.values())
    views = _policies(arms)
    stocks = {label: views[label]['eager'] for label in _STARTS}
    starts, influenced = {}, set()
    for label, tasks in arms.items():
        policies = views[label]
        orders, denied = _rotations(tasks, costs, eager_first, stocks, policies)
        influenced.update(denied)
        fixed = _fixed(policies, stocks)
        for item in fixed.values():
            item['prompt_saving_vs_eager_first'] = 1 - item['work']['prompt'] / eager_first
        starts[label] = dict(policies=fixed, orders=orders, distinct_routes_influenced=len(denied),
                             observed_ceiling=_observed_ceiling(tasks, costs))
    all_orders_pass = all(order['passed'] for start in starts.values() for order in start['orders'])
    ceiling_valid = all(not start['observed_ceiling']['breaches'] for start in starts.values())
    return dict(starts=starts, eager_first_prompt=eager_first, all_orders_pass=all_orders_pass,
                eager_drift=_compare(stocks['S1'], stocks['S2']),
                distinct_routes_influenced=len(influenced), ceiling_valid=ceiling_valid,
                screen=all_orders_pass and ceiling_valid)


def _regression(views):
    stocks = {label: views[label]['eager'] for label in _STARTS}
    starts = {label: dict(policies=_fixed(view, stocks),
                          preserved=all(row['verified'] for row in view['insured'][1].values()))
              for label, view in views.items()}
    return dict(starts=starts, eager_drift=_compare(stocks['S1'], stocks['S2']),
                preserved=all(start['preserved'] for start in starts.values()))


def study(source: Path) -> dict:
    from deep256_dual_inputs import hard

    groups, clean_timing, evidence = hard(source)
    need(type(clean_timing) is bool and isinstance(evidence, str) and
         re.fullmatch(r'[0-9a-f]{64}', evidence) is not None, 'invalid budget frontier evidence')
    need(groups.keys() == set(_STARTS) and
         all(arm.keys() == {*_DOMAINS, 'regression'} for arm in groups.values()),
         'incomplete budget frontier bookends')
    domains = {domain: _domain({label: groups[label][domain] for label in _STARTS})
               for domain in _DOMAINS}
    regression = _regression(_policies({label: groups[label]['regression'] for label in _STARTS}))
    return dict(evidence_sha256=evidence, clean_timing=clean_timing, domains=domains,
                regression=regression,
                distinct_routes_influenced=sum(item['distinct_routes_influenced'] for item in domains.values()),
                screen=regression['preserved'] and all(item['screen'] for item in domains.values()))
