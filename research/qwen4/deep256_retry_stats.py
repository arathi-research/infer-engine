"""Paired verified repairs per elapsed hour for the 16-task retry study."""
import math
import random


def _invalid(reason):
    return dict(passed=False, reasons=[reason], ratio=None, drift=None,
                paired_ci95=[None, None], gained=[], lost=[])


def _ratio(pairs):
    # All attempts cost time, including those that never pass. The hour factor cancels.
    baseline = trial = left_s = trial_s = right_s = 0
    for before, after, left, elapsed, right in pairs:
        baseline += before
        trial += after
        left_s += left
        trial_s += elapsed
        right_s += right
    if not baseline:
        return None
    return (trial * min(left_s, right_s)) / (baseline * trial_s)


def compare(left, trial, right):
    """Require six verified baseline repairs, as in the original productivity study.

    Resample whole task triplets, choosing the faster baseline anew in each draw.
    """
    arms = left, trial, right
    if any(len(rows) != 16 for rows in arms):
        return _invalid('expected 16 tasks per arm')
    names = set()
    pairs, gained, lost = [], [], []
    for a, b, c in zip(*arms):
        name = a['name']
        if not isinstance(name, str) or not name or name in names or name != b['name'] or name != c['name']:
            return _invalid('invalid, duplicate or unpaired task name or order')
        names.add(name)
        for row in (a, b, c):
            seconds = row['seconds']
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
                return _invalid('invalid task time')
            checks = row['checks']
            if not checks or any(type(check['ok']) is not bool for check in checks):
                return _invalid('missing or invalid verdict')
        if not a['checks'][0]['ok'] == b['checks'][0]['ok'] == c['checks'][0]['ok']:
            return _invalid('first-pass verdicts differ')
        before, after = a['checks'][-1]['ok'], b['checks'][-1]['ok']
        if before != c['checks'][-1]['ok']:
            return _invalid('baseline final verdicts differ')
        if before != after:
            (gained if after else lost).append(name)
        pairs.append((before, after, a['seconds'], b['seconds'], c['seconds']))

    if sum(pair[0] for pair in pairs) < 6:
        return _invalid('fewer than six verified baseline repairs')
    ratio = _ratio(pairs)
    l, r = (sum(row['seconds'] for row in rows) for rows in (left, right))
    drift = max(l, r) / min(l, r)
    rng = random.Random(173)
    boots = []
    for _ in range(10000):
        sample = _ratio(rng.choices(pairs, k=len(pairs)))
        if sample is not None:
            boots.append(sample)
    boots.sort()
    ci = [boots[int(len(boots) * q)] for q in (.025, .975)]
    reasons = []
    if not gained:
        reasons.append('no new verified repair')
    if lost:
        reasons.append('lost verified repairs')
    if ratio <= max(1.01, drift):
        reasons.append('gain within drift or 1% floor')
    if ci[0] <= 1:
        reasons.append('paired interval includes no gain')
    return dict(passed=not reasons, reasons=reasons, ratio=ratio, drift=drift,
                paired_ci95=ci, gained=gained, lost=lost)
