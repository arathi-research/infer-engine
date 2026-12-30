"""Account for the preregistered finite payback panel, without extrapolation.

The caller authenticates the complete equal panel and handback before calling.
All durations and decision comparisons are integer nanoseconds.
"""

from native_inputs import ORDER
import native_payback_inputs as inputs
import native_payback_oracle as oracle


_RESETS = (3, 7)
_REVISION = (11, 12)


def evaluate(diagnostic, metrics, coding):
    """Return the outcome and independent, observed-cost accounting."""
    oracle.validate_grade(coding)
    verified = sum(row['verified'] for row in coding)
    checks = sum(row['elapsed_ns'] for row in coding)
    arms = {}
    for arm in ORDER:
        evidence = metrics['arms'][arm]
        rows = evidence['rows']
        arms[arm] = dict(
            elapsed_ns=evidence['elapsed_ns'],
            first_ns=sum(row['first_ns'] for row in rows),
            captured_bytes=sum(row['captured_bytes'] for row in rows),
            restored_bytes=sum(row['restored_bytes'] for row in rows),
            peak_cache_bytes=max(row['cache_bytes'] for row in rows),
            reset_elapsed_ns=[rows[i]['elapsed_ns'] for i in _RESETS],
            revision_elapsed_ns=[rows[i]['elapsed_ns'] for i in _REVISION],
        )

    groups = []
    for start in inputs.STARTS:
        cells = []
        check_ns = count = 0
        costs = dict.fromkeys(ORDER, 0)
        for k, grade in enumerate(coding, 1):
            check_ns += grade['elapsed_ns']
            count += grade['verified']
            costs = {arm: costs[arm] + metrics['arms'][arm]['rows'][start + k - 1]['elapsed_ns']
                     + grade['elapsed_ns'] for arm in ORDER}
            faster = min(costs['A1'], costs['A2'])
            slower = max(costs['A1'], costs['A2'])
            stable = 10 * slower <= 11 * faster
            quality = verified >= 2 and count >= 1
            strict = stable and quality and all(costs[arm] < faster for arm in ('B1', 'B2'))
            useful = stable and quality and all(10 * costs[arm] <= 9 * faster for arm in ('B1', 'B2'))
            cells.append(dict(k=k, checks_elapsed_ns=check_ns, verified=count,
                              cost_ns=costs, stable=stable, quality=quality,
                              strict=strict, useful=useful))

        def threshold(flag):
            return next((cell['k'] for i, cell in enumerate(cells)
                         if all(later[flag] for later in cells[i:])), None)

        groups.append(dict(cut=diagnostic['requests']['A'][start]['cut'], cells=cells,
                           strict_threshold=threshold('strict'), useful_threshold=threshold('useful')))

    largest = groups[-1]['cells'][-1]
    if largest['useful']:
        outcome = 'lead'
    elif verified < 2:
        outcome = 'coding_failure'
    elif not largest['stable']:
        outcome = 'noisy'
    else:
        outcome = 'retain'
    return outcome, dict(checks_elapsed_ns=checks, verified=verified, arms=arms, cuts=groups)
