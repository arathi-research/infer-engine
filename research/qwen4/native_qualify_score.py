"""Integer gates for the registered twelve-repair qualification panel."""

import native_first_score as first
import native_inputs
import native_repair_inputs as inputs
import native_repair_oracle as oracle
import native_repair_result as repair


_TASKS = tuple(i for i, case in enumerate(inputs.CASES) if case is not None)


def _same_verdicts(coding):
    # A pass on a different case cannot offset a regression on a prior solve.
    for row in coding:
        expected = (row['domain'], row['name']) != ('telemetry', 'rollup_failures')
        if row['primary'] is not expected or row['holdout'] is not expected:
            return False
    return True


def evaluate(_diagnostic, metrics, coding):
    """Score complete, already authenticated and matched evidence only."""
    oracle.validate_grade(coding)
    quality = _same_verdicts(coding)
    if tuple(metrics['arms']) != native_inputs.ORDER:
        raise ValueError('incomplete qualification arms')
    for arm, evidence in metrics['arms'].items():
        rows = evidence['rows']
        if len(rows) != inputs.NROWS or any(row['elapsed_ns'] <= 0 for row in rows):
            raise ValueError('incomplete qualification panel')
        slots = 4096 if arm[0] == 'A' else 8192
        if any(row['first']['slots'] != slots for row in rows):
            raise ValueError('inconsistent expert slots')

    timing = repair._timing(metrics, coding)
    arms = timing['arms']
    for arm in native_inputs.ORDER:
        rows = metrics['arms'][arm]['rows']
        arms[arm]['slots'] = rows[0]['first']['slots']
        arms[arm]['task'] = first._aggregate([rows[i] for i in _TASKS])
        arms[arm]['ordinals'] = {
            str(i): dict(first_ns=rows[i]['first_ns'],
                         elapsed_ns=rows[i]['elapsed_ns'],
                         checks_elapsed_ns=grade['elapsed_ns'],
                         cost_ns=rows[i]['elapsed_ns'] + grade['elapsed_ns'])
            for i, grade in zip(_TASKS, coding, strict=True)
        }

    def bounds(get):
        a1, a2 = (get(arms[arm]) for arm in ('A1', 'A2'))
        return min(a1, a2), abs(a1 - a2), max(get(arms[arm]) for arm in ('B1', 'B2'))

    def at_most(get, percent):
        fast, _, slow = bounds(get)
        return 100 * slow <= percent * fast

    def less(key):
        fast, _, slow = bounds(lambda arm: arm['task'][key])
        return slow < fast

    # Charge all thirteen requests, but don't credit a faster reset as
    # faster prompt processing or less expert dispatch on the twelve tasks.
    cost_a, cost_spread, cost_b = bounds(lambda arm: arm['cost_ns'])
    first_a, first_spread, first_b = bounds(lambda arm: arm['task']['first_ns'])
    ordinal_checks = {
        key: dict(first=at_most(lambda arm: arm['ordinals'][key]['first_ns'], 103),
                  cost=at_most(lambda arm: arm['ordinals'][key]['cost_ns'], 103))
        for key in arms['A1']['ordinals']
    }
    project_checks = {
        domain: at_most(lambda arm: arm['projects'][domain]['cost_ns'], 95)
        for domain in arms['A1']['projects']
    }
    gates = dict(stable_cost=10 * cost_spread <= cost_a, stable_first=10 * first_spread <= first_a,
                 cost_saving=100 * cost_b <= 90 * cost_a, first_saving=100 * first_b <= 95 * first_a,
                 cost_beyond_spread=cost_a - cost_b > cost_spread,
                 first_beyond_spread=first_a - first_b > first_spread,
                 projects=all(project_checks.values()),
                 individual=all(check['first'] and check['cost'] for check in ordinal_checks.values()),
                 fewer_cpu_rows=less('cpu_rows'), less_dispatch=less('dispatch_ns'))
    timing.update(verified=sum(row['verified'] for row in coding), quality=quality,
                  gates=gates, project_checks=project_checks, ordinal_checks=ordinal_checks)
    if not quality:
        outcome = 'coding_failure'
    elif not gates['stable_cost'] or not gates['stable_first']:
        outcome = 'noisy'
    elif all(gates.values()):
        outcome = 'lead'
    else:
        outcome = 'retain'
    return outcome, timing
