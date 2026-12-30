"""Integer-only accounting for the fixed expert-inventory comparison."""

import native_first_oracle as oracle
from native_inputs import ORDER


_STARTS = (0, 4, 8)
_CONTROLS = (3, 7, 11, 12)
_PROFILE_SUMS = ('windows', 'calls', 'cpu_jobs', 'cpu_rows', 'gpu_rows', 'run_ns',
                 'dispatch_ns', 'doorbell_ns', 'commit_ns', 'wait_ns', 'wait_calls',
                 'reset_ns')


def _aggregate(rows):
    for row in rows:
        profile = row['first']
        values = [row[key] for key in ('first_ns', 'elapsed_ns', 'capture_ns', 'restore_ns')]
        values.extend(profile[key] for key in _PROFILE_SUMS)
        if any(type(value) is not int or value < 0 for value in values):
            raise ValueError('invalid first-prediction accounting')
        if (profile['dispatch_ns'] + profile['doorbell_ns'] > profile['run_ns'] or
                profile['run_ns'] + profile['commit_ns'] + profile['wait_ns'] +
                profile['reset_ns'] + row['capture_ns'] + row['restore_ns'] > row['first_ns'] or
                row['first_ns'] > row['elapsed_ns']):
            raise ValueError('inconsistent first-prediction accounting')
    first = sum(row['first_ns'] for row in rows)
    reply = sum(row['elapsed_ns'] for row in rows)
    capture = sum(row['capture_ns'] for row in rows)
    restore = sum(row['restore_ns'] for row in rows)
    profile = {key: sum(row['first'][key] for row in rows) for key in _PROFILE_SUMS}
    checkpoint = capture + restore
    remaining_run = profile['run_ns'] - profile['dispatch_ns'] - profile['doorbell_ns']
    other = first - (profile['run_ns'] + profile['commit_ns'] + profile['wait_ns'] +
                     profile['reset_ns'] + checkpoint)
    if remaining_run < 0 or other < 0 or reply < first:
        raise ValueError('inconsistent first-prediction accounting')
    return dict(first_ns=first, reply_ns=reply, post_first_ns=reply-first,
                capture_ns=capture, restore_ns=restore, checkpoint_ns=checkpoint,
                remaining_run_ns=remaining_run, other_ns=other, **profile)


def evaluate(diagnostic, metrics, coding):
    """Score the nine actual task rows, charging each set of checks once."""
    oracle.validate_grade(coding)
    checks = sum(grade['elapsed_ns'] for grade in coding)
    verified = sum(grade['verified'] for grade in coding)
    arms = {}
    for arm in ORDER:
        evidence = metrics['arms'][arm]
        rows = evidence['rows']
        if len(rows) != 13:
            raise ValueError('incomplete first-prediction panel')
        slots = rows[0]['first']['slots']
        if slots != (4096 if arm.startswith('A') else 8192) or any(
                row['first']['slots'] != slots for row in rows):
            raise ValueError('inconsistent expert slots')
        cuts = [_aggregate(rows[start:start + 3]) for start in _STARTS]
        task = _aggregate([rows[i] for start in _STARTS for i in range(start, start + 3)])
        arms[arm] = dict(task, slots=slots, elapsed_ns=evidence['elapsed_ns'],
                         checks_elapsed_ns=checks, charged_reply_ns=task['reply_ns'] + checks,
                         cuts=cuts, controls={str(i): _aggregate([rows[i]]) for i in _CONTROLS})

    def bounds(key):
        a = sorted((arms['A1'][key], arms['A2'][key]))
        b = max(arms['B1'][key], arms['B2'][key])
        return a[0], a[1] - a[0], b

    def stable(key):
        fast, spread, _ = bounds(key)
        return 10 * spread <= fast

    def saving(key):
        fast, _, slow = bounds(key)
        return 100 * slow <= 95 * fast

    def beyond_spread(key):
        fast, spread, slow = bounds(key)
        return fast - slow > spread

    def less(key):
        fast, _, slow = bounds(key)
        return slow < fast

    gates = dict(stable_first=stable('first_ns'), stable_reply=stable('charged_reply_ns'),
                 first_saving=saving('first_ns'), reply_saving=saving('charged_reply_ns'),
                 first_beyond_spread=beyond_spread('first_ns'),
                 reply_beyond_spread=beyond_spread('charged_reply_ns'),
                 fewer_cpu_rows=less('cpu_rows'), less_dispatch=less('dispatch_ns'))
    if verified < 3:
        outcome = 'coding_failure'
    elif not gates['stable_first'] or not gates['stable_reply']:
        outcome = 'noisy'
    elif all(gates.values()):
        outcome = 'lead'
    else:
        outcome = 'retain'
    return outcome, dict(checks_elapsed_ns=checks, verified=verified, arms=arms, gates=gates)
