"""Replay observed project repair paths and compare token-price frontiers."""
from fractions import Fraction
from pathlib import Path

from deep256_panel import need
import deep256_project_score as project_score
import deep256_select_inputs as select_inputs

STARTS = ('S1', 'S2')
DOMAINS = ('library', 'telemetry')
POLICIES = ('eager', 'selected_feedback', 'selected_full', 'local_full')
PRICES = (1, 4, 16, 64)


def _path(task, policy):
    need(policy in POLICIES, 'invalid repair policy')
    if policy == 'eager':
        return project_score.calls(task, 'full')
    if policy == 'selected_feedback':
        return project_score.calls(task, 'selected')
    first = task['selected' if policy == 'selected_full' else 'local']
    # A hidden failure is not public feedback. A pristine full answer is an
    # observed independent call, not a revision of the first answer.
    return (first,) if first['primary'] else (first, task['full'])


def _policy(tasks, policy):
    paths = {name: _path(task, policy) for name, task in tasks.items()}
    need(bool(paths), 'empty repair domain')
    rows = [row for path in paths.values() for row in path]
    for row in rows:
        need(type(row.get('n')) is int and row['n'] >= 0 and
             type(row.get('out')) is int and row['out'] >= 0 and
             type(row.get('primary')) is bool and type(row.get('verified')) is bool and
             (row.get('holdout') is None or type(row['holdout']) is bool),
             'invalid repair observation')
    final = {name: path[-1] for name, path in paths.items()}
    by_task = [(sum(row['n'] for row in path), sum(row['out'] for row in path))
               for path in paths.values()]
    report = dict(tasks=len(paths), calls=len(rows), extra_calls=len(rows)-len(paths),
                  worst_task_extra_calls=max(len(path)-1 for path in paths.values()),
                  input=sum(row['n'] for row in rows), output=sum(row['out'] for row in rows),
                  primary=sum(row['primary'] for row in final.values()),
                  verified=sum(row['verified'] for row in final.values()),
                  public_failures=sum(not row['primary'] for row in final.values()),
                  hidden_failures=sum(row['holdout'] is False for row in final.values()),
                  hidden_only=sum(row['primary'] and row['holdout'] is False for row in final.values()),
                  observed_public_failures=sum(not row['primary'] for row in rows),
                  observed_hidden_failures=sum(row['holdout'] is False for row in rows))
    report['bills'] = {str(p): dict(total=report['input'] + p*report['output'],
                                    worst_task=max(i+p*o for i, o in by_task)) for p in PRICES}
    return report, final


def _compare(base, trial):
    b, bf = base
    t, tf = trial
    need(bf.keys() == tf.keys(), 'unpaired repair tasks')
    di, do = t['input']-b['input'], t['output']-b['output']
    crossover = None
    if do:
        point = Fraction(-di, do)
        crossover = dict(numerator=point.numerator, denominator=point.denominator,
                         nonnegative=point >= 0)
    gates = dict(no_lost_solve=all(not bf[k]['verified'] or tf[k]['verified'] for k in bf),
                 input_saving=b['input'] > 0 and 4*t['input'] <= 3*b['input'],
                 no_larger_bill_any_price=di <= 0 and do <= 0)
    return dict(gates=gates, passed=all(gates.values()),
                bill_difference=dict(constant=di, output_multiplier=do, crossover=crossover,
                                     equal_at_all_prices=di == 0 and do == 0),
                prices={str(p): di+p*do for p in PRICES})


def study(source: Path) -> dict:
    groups, _timing, evidence = select_inputs.project(source)
    need(type(groups) is dict and groups.keys() == set(STARTS), 'invalid project starts')
    need(type(evidence) is str and len(evidence) == 64 and
         all(c in '0123456789abcdef' for c in evidence), 'invalid evidence digest')
    need(all(type(groups[s]) is dict and groups[s].keys() == {*DOMAINS, 'regression'}
             for s in STARTS), 'invalid project domains')
    domains = {}
    for domain in DOMAINS:
        values = {s: {p: _policy(groups[s][domain], p) for p in POLICIES} for s in STARTS}
        comparisons = {p: {f'{a}_vs_{b}': _compare(values[b]['eager'], values[a][p])
                           for a in STARTS for b in STARTS} for p in POLICIES[1:]}
        domains[domain] = dict(starts={s: {p: values[s][p][0] for p in POLICIES} for s in STARTS},
                               comparisons=comparisons)
    regression = {s: _policy(groups[s]['regression'], 'eager')[0] for s in STARTS}
    regression_ok = all(r['verified'] == r['tasks'] for r in regression.values())
    qualified = {p: regression_ok and all(
        all(c['passed'] for c in domains[d]['comparisons'][p].values()) for d in DOMAINS)
        for p in POLICIES[1:]}
    return dict(evidence_sha256=evidence, domains=domains, regression=regression,
                regression_passed=regression_ok, qualified=qualified, screen=any(qualified.values()))
