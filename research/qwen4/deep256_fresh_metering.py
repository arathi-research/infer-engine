"""Independent cloud metering repair tasks and explicit mutation-study cases."""

_TIER = '''def met_tiered(units, tiers):
    if units < 0:
        raise ValueError('negative usage')
    left = units
    cost = 0
    for capacity, price in tiers:
        take = min(left, capacity)
        cost += take * price
        left -= take
    if left:
        raise ValueError('capacity exceeded')
    return cost
'''

_CREDIT = '''def met_credits(charges, credits):
    remaining = [credit[1] for credit in credits]
    order = sorted(range(len(credits)), key=lambda i: (credits[i][0], i))
    due = 0
    for day, amount in charges:
        for i in order:
            if credits[i][0] >= day:
                used = min(amount, remaining[i])
                remaining[i] -= used
                amount -= used
        due += amount
    return [due, remaining]
'''

_LIMIT = '''def met_window(events, window, cap):
    accepted = []
    result = []
    for time, units in events:
        active = []
        for old_time, old_units in accepted:
            if old_time > time - window:
                active.append([old_time, old_units])
        accepted = active
        ok = sum(row[1] for row in accepted) + units <= cap
        result.append(ok)
        if ok:
            accepted.append([time, units])
    return result
'''

_PRORATE = '''def met_prorate(days, periods):
    total = 0
    for start, end, rate in periods:
        overlap = max(0, min(days, end) - max(0, start))
        total += overlap * rate // days
    return total
'''

_ALLOCATE = '''def met_allocate(users, included):
    total = sum(row[1] for row in users)
    if total == 0:
        return {row[0]: 0 for row in users}
    budget = min(included, total)
    shares = [budget * row[1] // total for row in users]
    left = budget - sum(shares)
    order = sorted(range(len(users)), key=lambda i: (-(budget * users[i][1] % total), users[i][0]))
    for i in order[:left]:
        shares[i] += 1
    return {users[i][0]: users[i][1] - shares[i] for i in range(len(users))}
'''

_PEAK = '''def met_daily_peak(readings, allowance, price):
    peaks = {}
    for day, value in readings:
        peaks[day] = max(peaks.get(day, 0), value)
    return sum(max(0, peak - allowance) * price for peak in peaks.values())
'''

PROBLEMS = (
    (
        'met_tiered',
        'Implement met_tiered(units, tiers). Units and each [capacity, price] are integers; capacities and prices are nonnegative. Charge successive blocks in listed order, each block covering at most its capacity, at its own integer price. Zero units cost zero. Negative units raise ValueError("negative usage"); units exceeding total capacity raise ValueError("capacity exceeded"). Return integer cost. Do not mutate inputs.',
        _TIER,
        _TIER.replace('left = units', 'left = max(0, units - 1)'),
        (([3, [[5, 4]]], 12), ([0, []], 0), ([5, [[5, 2]]], 10), ([-1, [[5, 2]]], ValueError('negative usage')), ([7, [[5, 2]]], ValueError('capacity exceeded'))),
        (([6, [[4, 3], [4, 1]]], 14), ([3, [[0, 9], [4, 2]]], 6), ([5, [[2, 1], [3, 5]]], 17)),
        _TIER.replace('cost += take * price', 'cost += take * tiers[0][1]'),
    ),
    (
        'met_credits',
        'Implement met_credits(charges, credits). Charges are [day, amount] in nondecreasing day order; credits are [expiry_day, amount] in arbitrary order. All values are nonnegative integers. Each charge uses unspent credits with expiry at least its day, earliest expiry first, breaking ties by original credit index. Uncovered amounts are due. Return [total_due, remaining_credit_amounts_in_original_order], including expired unused balances. Do not mutate inputs.',
        _CREDIT,
        _CREDIT.replace('credits[i][0] >= day', 'credits[i][0] > day'),
        (([[[2, 5]], [[2, 3], [4, 4]]], [0, [0, 2]]), ([[[1, 2], [3, 4]], [[1, 3], [5, 4]]], [0, [1, 0]]), ([[[7, 2]], [[6, 9]]], [2, [9]]), ([[], [[1, 5]]], [0, [5]])),
        (([[[1, 4], [3, 3]], [[5, 5], [2, 4]]], [0, [2, 0]]), ([[[1, 2]], [[9, 3], [1, 3]]], [0, [3, 1]]), ([[[2, 3]], [[4, 2], [4, 2]]], [0, [0, 1]])),
        _CREDIT.replace('sorted(range(len(credits)), key=lambda i: (credits[i][0], i))', 'range(len(credits))'),
    ),
    (
        'met_window',
        'Implement met_window(events, window, cap). Events [time, units] have nondecreasing integer times and nonnegative integer units; window is positive and cap nonnegative. Process in order, admitting an event iff its units plus admitted units with time strictly greater than time-window do not exceed cap. Rejected events never consume capacity. Events at the same time are processed in input order. Return admission booleans. Do not mutate inputs.',
        _LIMIT,
        _LIMIT.replace('old_time > time - window', 'old_time >= time - window'),
        (([[[0, 3], [5, 3]], 5, 3], [True, True]), ([[[1, 2], [2, 3], [3, 1]], 5, 5], [True, True, False]), ([[[0, 0], [0, 2]], 1, 2], [True, True]), ([[], 4, 0], [])),
        (([[[0, 4], [1, 3], [2, 1]], 5, 5], [True, False, True]), ([[[0, 2], [1, 2], [5, 1]], 5, 3], [True, False, True]), ([[[1, 6], [1, 0]], 3, 5], [False, True])),
        _LIMIT.replace('        if ok:\n            accepted.append([time, units])', '        accepted.append([time, units])'),
    ),
    (
        'met_prorate',
        'Implement met_prorate(days, periods). days is a positive integer billing-cycle length. Each independent period [start, end, rate] is a half-open interval with integer endpoints start <= end and a nonnegative integer full-cycle price in cents. Clip each period to [0, days), calculate floor(overlap_days * rate / days) separately for each period, then sum the integer cents. Periods may overlap and are billed independently. Return the sum without mutating inputs.',
        _PRORATE,
        _PRORATE.replace('min(days, end) - max(0, start)', 'min(days, end) - max(0, start) - 1'),
        (([30, [[0, 30, 1200]]], 1200), ([10, [[-2, 5, 100], [5, 12, 200]]], 150), ([10, [[4, 4, 19]]], 0), ([7, []], 0)),
        (([3, [[0, 1, 2], [1, 2, 2]]], 0), ([4, [[-1, 1, 3], [0, 3, 3]]], 2), ([5, [[0, 2, 4], [2, 5, 4]]], 3)),
        _PRORATE.replace('total += overlap * rate // days', 'total += overlap * rate').replace('    return total\n', '    return total // days\n'),
    ),
    (
        'met_allocate',
        'Implement met_allocate(users, included). users is a list of [unique_name, nonnegative_integer_usage], and included is a nonnegative integer. Allocate min(included, total usage) free units proportionally to usage: floor each exact share, then assign leftover units by descending fractional remainder, ties by lexicographically ascending name. Return a dictionary mapping each name to its usage minus its free allocation; if total usage is zero all values are zero. Do not mutate inputs.',
        _ALLOCATE,
        _ALLOCATE.replace('budget = min(included, total)', 'budget = 0'),
        (([[['a', 3], ['b', 1]], 2], {'a': 1, 'b': 1}), ([[['x', 0]], 10], {'x': 0}), ([[['a', 5], ['b', 3]], 0], {'a': 5, 'b': 3}), ([[['a', 2], ['b', 1]], 10], {'a': 0, 'b': 0})),
        (([[['z', 1], ['a', 1]], 1], {'z': 1, 'a': 0}), ([[['c', 1], ['b', 1], ['a', 1]], 2], {'c': 1, 'b': 0, 'a': 0}), ([[['z', 2], ['a', 2], ['m', 1]], 2], {'z': 1, 'a': 1, 'm': 1})),
        _ALLOCATE.replace('(-(budget * users[i][1] % total), users[i][0])', '(-(budget * users[i][1] % total), i)'),
    ),
    (
        'met_daily_peak',
        'Implement met_daily_peak(readings, allowance, price). Readings are [day, amount] pairs in arbitrary order, with nonnegative integers throughout. For each distinct observed day use its largest reading, subtract that day’s allowance down to zero, multiply by price, and sum. Unobserved days cost nothing. Return integer cost without changing readings.',
        _PEAK,
        _PEAK.replace('max(peaks.get(day, 0), value)', 'peaks.get(day, 0) + value'),
        (([[[1, 8], [1, 6]], 3, 2], 10), ([[[4, 2]], 5, 7], 0), ([[], 3, 2], 0), ([[[1, 2], [2, 3]], 0, 4], 20)),
        (([[[1, 5], [2, 4]], 3, 2], 6), ([[[3, 1], [2, 2]], 5, 3], 0), ([[[2, 7], [1, 7], [2, 4]], 2, 1], 10)),
        _PEAK.replace('sum(max(0, peak - allowance) * price for peak in peaks.values())', 'max(0, sum(peaks.values()) - allowance) * price'),
    ),
)
