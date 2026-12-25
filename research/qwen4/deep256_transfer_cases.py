"""Independent repair problems for an event equipment rental desk."""

_DOCK_WINDOWS = '''def dock_windows(opening, closing, capacity, bookings, need, duration):
    if closing < opening or capacity < 0 or need <= 0 or duration <= 0:
        raise ValueError('invalid request')
    changes = {opening: 0, closing: 0}
    for start, end, bays in bookings:
        if start >= end or bays <= 0:
            raise ValueError('invalid booking')
        start = max(start, opening)
        end = min(end, closing)
        if start < end:
            changes[start] = changes.get(start, 0) + bays
            changes[end] = changes.get(end, 0) - bays

    windows = []
    previous = opening
    used = 0
    for minute in sorted(changes):
        if previous < minute and capacity - used >= need:
            if windows and windows[-1][1] == previous:
                windows[-1][1] = minute
            else:
                windows.append([previous, minute])
        used += changes[minute]
        previous = minute
    return [[start, end] for start, end in windows if end - start >= duration]'''

_DISPATCH_LOTS = '''def dispatch_lots(lots, orders):
    stock = {}
    by_item = {}
    for code, item, released, expiry, quantity in lots:
        if code in stock or released >= expiry or quantity < 0:
            raise ValueError('invalid lot')
        stock[code] = quantity
        by_item.setdefault(item, []).append((expiry, released, code))
    for batches in by_item.values():
        batches.sort()

    picks = [None] * len(orders)
    for index in sorted(range(len(orders)), key=lambda i: orders[i][0]):
        day, item, requested = orders[index]
        if requested <= 0:
            raise ValueError('invalid quantity')
        missing = requested
        plan = []
        for expiry, released, code in by_item.get(item, []):
            if released <= day < expiry and stock[code]:
                take = min(missing, stock[code])
                plan.append([code, take])
                missing -= take
                if missing == 0:
                    break
        if missing == 0:
            picks[index] = plan
            for code, take in plan:
                stock[code] -= take
    return {'picks': picks, 'remaining': stock}'''

_QUOTE_PACKS = '''def quote_packs(units, packs):
    if units < 0 or any(size <= 0 or price < 0 for code, size, price in packs):
        raise ValueError('invalid quote')
    if not units:
        return {'cost': 0, 'extra': 0, 'packs': []}
    if not packs:
        return None

    limit = units + max(size for code, size, price in packs) - 1
    exact = [None] * (limit + 1)
    exact[0] = (0, 0, [])
    for total in range(1, limit + 1):
        for code, size, price in packs:
            if size > total or exact[total - size] is None:
                continue
            cost, count, codes = exact[total - size]
            option = (cost + price, count + 1, sorted(codes + [code]))
            if exact[total] is None or option < exact[total]:
                exact[total] = option

    best = None
    for total in range(units, limit + 1):
        if exact[total] is None:
            continue
        cost, count, codes = exact[total]
        extra = total - units
        rank = (cost, extra, count, codes)
        if best is None or rank < best:
            best = rank
            quote = {'cost': cost, 'extra': extra, 'packs': codes}
    return quote'''

_SPLIT_CREDIT = '''def split_credit(credit, lines):
    if credit < 0 or any(weight <= 0 or cap < 0 for code, weight, cap in lines):
        raise ValueError('invalid credit')
    awards = {code: 0 for code, weight, cap in lines}
    active = [i for i in range(len(lines)) if lines[i][2]]
    left = credit
    while left and active:
        total = sum(lines[i][1] for i in active)
        capped = [i for i in active if left * lines[i][1] >= total * lines[i][2]]
        if capped:
            for i in capped:
                code, weight, cap = lines[i]
                awards[code] = cap
                left -= cap
            active = [i for i in active if i not in capped]
            continue

        fractions = []
        for i in active:
            code, weight, cap = lines[i]
            awards[code] = left * weight // total
            remainder = left * weight % total
            fractions.append((-remainder, i))
        left -= sum(awards[lines[i][0]] for i in active)
        for _, i in sorted(fractions)[:left]:
            awards[lines[i][0]] += 1
        left = 0
    return {'awards': awards, 'unused': left}'''

_ASSIGN_BOOTHS = '''def assign_booths(booths, groups):
    bits = {booth: 1 << i for i, booth in enumerate(booths)}
    states = {0: []}
    for choices in groups:
        following = {}
        for used, ranks in states.items():
            for rank in range(len(choices) + 1):
                if rank == len(choices):
                    bit = 0
                else:
                    bit = bits.get(choices[rank])
                    if bit is None or used & bit:
                        continue
                mask = used | bit
                candidate = ranks + [rank]
                if mask not in following or candidate < following[mask]:
                    following[mask] = candidate
        states = following

    best = None
    for ranks in states.values():
        missed = sum(rank == len(choices) for rank, choices in zip(ranks, groups))
        score = (missed, ranks)
        if best is None or score < best:
            best = score
            selected = ranks
    return [choices[rank] if rank < len(choices) else None
            for choices, rank in zip(groups, selected)]'''

_SHIPMENT_ROUTE = '''def shipment_route(origin, target, ready, transfer, legs):
    if transfer < 0 or any(start >= end for code, src, dst, start, end in legs):
        raise ValueError('invalid timetable')
    if origin == target:
        return {'arrival': ready, 'trips': []}

    arrivals = {}
    for code, src, dst, start, end in sorted(legs, key=lambda leg: leg[3]):
        if src == origin and start >= ready:
            trips = [code]
        else:
            options = [(time, path) for time, path in arrivals.get(src, [])
                       if time + transfer <= start]
            if not options:
                continue
            time, path = min(options, key=lambda row: (len(row[1]), row[1]))
            trips = path + [code]
        arrivals.setdefault(dst, []).append((end, trips))

    if target not in arrivals:
        return None
    arrival, trips = min(arrivals[target], key=lambda row: (row[0], len(row[1]), row[1]))
    return {'arrival': arrival, 'trips': trips}'''


PROBLEMS = (
    (
        'dock_windows',
        'Return maximal continuous [start, end] windows during opening hours where at least need loading bays '
        'are free throughout, keeping only windows of length at least duration, in chronological order. Return '
        'the full windows, not possible start times. Times are integer minutes and all intervals are half-open. '
        'Each unsorted booking [start, end, bays] occupies that many of the capacity bays; overlapping bookings '
        'add, even beyond capacity. Bays are interchangeable: changes in the number occupied need not interrupt '
        'a window. Ignore occupancy outside [opening, closing). All numbers are integers. First raise '
        "ValueError('invalid request') for closing before opening, negative capacity or nonpositive need or duration. "
        "Raise ValueError('invalid booking') for any nonpositive length or bay count, even outside business hours.",
        _DOCK_WINDOWS,
        _DOCK_WINDOWS.replace('previous < minute', 'minute - previous >= duration'),
        (
            ([10, 20, 2, [], 2, 10], [[10, 20]]),
            ([0, 12, 4, [[7, 10, 2], [2, 7, 1]], 2, 8], [[0, 12]]),
            ([0, 20, 3, [[7, 12, 2], [1, 15, 1]], 2, 6], [[0, 7], [12, 20]]),
            ([5, 25, 4, [[21, 30, 4], [0, 9, 3], [12, 16, 5]], 2, 4], [[16, 21]]),
            ([0, 9, 2, [[3, 5, 2], [5, 6, 2]], 1, 3], [[0, 3], [6, 9]]),
            ([0, 10, 3, [[2, 8, 1], [4, 6, 1]], 2, 4], [[0, 4], [6, 10]]),
            ([5, 5, 2, [], 1, 1], []),
            ([1, 12, 1, [], 2, 3], []),
            ([2, 5, 1, [[7, 7, 1]], 1, 2], ValueError('invalid booking')),
            ([4, 3, 1, [[0, 2, 0]], 1, 1], ValueError('invalid request')),
        ),
    ),
    (
        'dispatch_lots',
        'Lots are [code, item, release_day, expiry_day, quantity]; orders are [day, item, requested]. Codes and '
        'items are strings, all numbers integers. Process orders by increasing day, in input order for ties. '
        'Fill an order completely or leave stock untouched. Take only the matching item released on or before '
        'that day and not yet expired (expiry day excluded). Use earliest expiry first, then earliest release, '
        'then lexicographically smallest code. Return a dict with picks in ORIGINAL order positions (each null '
        'for an unfilled order or a list of [code, positive quantity] in picking order), and remaining mapping '
        'every lot code to its final quantity, including expired and empty lots. First reject duplicate codes, '
        "negative stock or release >= expiry with ValueError('invalid lot'); nonpositive requests raise "
        "ValueError('invalid quantity').",
        _DISPATCH_LOTS,
        _DISPATCH_LOTS.replace('            for code, take in plan:\n                stock[code] -= take',
                               '        for code, take in plan:\n            stock[code] -= take'),
        (
            ([[], [[5, 'tent', 1]]], {'picks': [None], 'remaining': {}}),
            ([[['a', 'mat', 1, 8, 3]], [[2, 'mat', 4], [2, 'mat', 3]]],
             {'picks': [None, [['a', 3]]], 'remaining': {'a': 0}}),
            ([[['b', 'mat', 0, 6, 3], ['a', 'mat', 0, 4, 2]], [[3, 'mat', 6]]],
             {'picks': [None], 'remaining': {'a': 2, 'b': 3}}),
            ([[['a', 'pen', 3, 6, 2]], [[5, 'pen', 2], [3, 'pen', 1], [4, 'pen', 1]]],
             {'picks': [None, [['a', 1]], [['a', 1]]], 'remaining': {'a': 0}}),
            ([[['b', 'kit', 1, 8, 4], ['z', 'kit', 3, 6, 2], ['c', 'kit', 0, 8, 1]], [[4, 'kit', 5]]],
             {'picks': [[['z', 2], ['c', 1], ['b', 2]]], 'remaining': {'b': 2, 'z': 0, 'c': 0}}),
            ([[['z', 'mic', 2, 4, 1], ['a', 'mic', 2, 4, 1], ['b', 'amp', 1, 5, 3]],
              [[1, 'mic', 1], [2, 'mic', 1], [4, 'mic', 1]]],
             {'picks': [None, [['a', 1]], None], 'remaining': {'a': 0, 'z': 1, 'b': 3}}),
            ([[['a', 'mat', 1, 2, 0]], []], {'picks': [], 'remaining': {'a': 0}}),
            ([[['a', 'x', 1, 2, 1], ['a', 'y', 2, 3, 3]], []], ValueError('invalid lot')),
            ([[], [[0, 'mic', 0]]], ValueError('invalid quantity')),
        ),
    ),
    (
        'quote_packs',
        'Buy at least units disposable wristbands from packs [code, size, price] with unlimited copies of '
        'each. Codes are distinct strings. Sizes and units are integer counts, prices integer cents. Among '
        'all sufficient purchases minimize, in order: total cost, surplus wristbands, number of packs, and '
        'the lexicographically sorted list of purchased codes compared as a list. Return a dict with cost '
        '(total cents), extra (surplus count), and packs (that sorted code list with repetitions). Return None '
        'if impossible; buying nothing is valid for zero units. Even for a zero order, reject negative units '
        "or prices and nonpositive sizes with ValueError('invalid quote'). Valid units and sizes are at most 100.",
        _QUOTE_PACKS,
        _QUOTE_PACKS.replace('(cost, extra, count, codes)', '(cost, count, extra, codes)'),
        (
            ([0, []], {'cost': 0, 'extra': 0, 'packs': []}),
            ([3, []], None),
            ([6, [['big', 7, 10], ['pair', 2, 4], ['half', 3, 5]]],
             {'cost': 10, 'extra': 0, 'packs': ['half', 'half']}),
            ([7, [['s', 4, 3], ['x', 10, 6]]], {'cost': 6, 'extra': 1, 'packs': ['s', 's']}),
            ([9, [['a', 3, 3], ['z', 9, 9]]], {'cost': 9, 'extra': 0, 'packs': ['z']}),
            ([10, [['b', 5, 4], ['c', 6, 5], ['a', 4, 3]]], {'cost': 8, 'extra': 0, 'packs': ['a', 'c']}),
            ([8, [['one', 8, 6], ['two', 5, 2]]], {'cost': 4, 'extra': 2, 'packs': ['two', 'two']}),
            ([5, [['a', 3, 0], ['b', 2, 0], ['c', 9, 0]]], {'cost': 0, 'extra': 0, 'packs': ['a', 'b']}),
            ([0, [['bad', 0, 5]]], ValueError('invalid quote')),
        ),
    ),
    (
        'split_credit',
        'Apportion an integer credit in cents among invoice lines [code, weight, cap], with distinct string '
        'codes and integer weights and caps. Return a dict with awards mapping every code to whole cents and '
        'unused for any cents beyond all caps. Start with zero awards. Among lines with positive caps, compute '
        'exact shares proportional to weight. Give every line whose share meets or exceeds its cap that cap, '
        'remove those lines and recompute shares of the remaining credit among remaining lines; repeat as needed. '
        'Only when no line meets its cap, round those final shares down and give one more cent each to the '
        'largest fractional remainders until exhausted, breaking ties by original input position. Use integer '
        "arithmetic. Raise ValueError('invalid credit') for negative credit, negative caps or nonpositive weights.",
        _SPLIT_CREDIT,
        _SPLIT_CREDIT.replace('remainder = left * weight', 'remainder = credit * weight'),
        (
            ([8, []], {'awards': {}, 'unused': 8}),
            ([0, [['a', 3, 7]]], {'awards': {'a': 0}, 'unused': 0}),
            ([5, [['z', 1, 6], ['b', 1, 6], ['a', 1, 6]]],
             {'awards': {'z': 2, 'b': 2, 'a': 1}, 'unused': 0}),
            ([7, [['a', 6, 1], ['b', 1, 8], ['c', 4, 8]]],
             {'awards': {'a': 1, 'b': 1, 'c': 5}, 'unused': 0}),
            ([4, [['a', 8, 2], ['b', 1, 5], ['c', 2, 5]]],
             {'awards': {'a': 2, 'b': 1, 'c': 1}, 'unused': 0}),
            ([10, [['w', 10, 1], ['x', 4, 4], ['y', 1, 8], ['z', 2, 8]]],
             {'awards': {'w': 1, 'x': 4, 'y': 2, 'z': 3}, 'unused': 0}),
            ([15, [['a', 1, 4], ['b', 3, 6], ['c', 9, 0]]],
             {'awards': {'a': 4, 'b': 6, 'c': 0}, 'unused': 5}),
            ([11, [['a', 1, 20], ['b', 3, 20]]], {'awards': {'a': 3, 'b': 8}, 'unused': 0}),
            ([0, [['a', 0, 2]]], ValueError('invalid credit')),
        ),
    ),
    (
        'assign_booths',
        'Assign exhibition booths to visiting groups. booths lists up to ten distinct available string IDs. '
        'groups is in registration order; each element is a list of distinct acceptable booth IDs, best first. '
        'Ignore unavailable IDs, never assign an unlisted choice, and use each booth at most once. Return one '
        'booth ID or None per group, in registration order. First maximize the number of groups assigned, even '
        'if this makes an earlier group settle for a less preferred choice. Among all maximum placements, '
        'give priority to groups strictly in registration order: at the first differing group, prefer its '
        'higher-ranked choice, with no booth worse than any acceptable choice. Later groups cannot outweigh '
        'that difference. There can be up to twenty groups, including groups with no acceptable booths.',
        _ASSIGN_BOOTHS,
        _ASSIGN_BOOTHS.replace('score = (missed, ranks)', 'score = (missed, sum(ranks), ranks)'),
        (
            ([['A', 'B'], []], []),
            ([[], [['A'], [], ['A', 'B']]], [None, None, None]),
            ([['A', 'B'], [['A', 'B'], ['A']]], ['B', 'A']),
            ([['A', 'B', 'C'], [['A', 'B'], ['A', 'X', 'C']]], ['A', 'C']),
            ([['A', 'B', 'C', 'D'], [['A', 'B'], ['A', 'C'], ['C', 'D']]], ['A', 'C', 'D']),
            ([['A'], [['X', 'A'], ['A']]], ['A', None]),
            ([['B', 'A'], [['A', 'B'], ['A', 'B'], ['B']]], ['A', 'B', None]),
            ([['B', 'A', 'C'], [[], ['X', 'C'], ['A'], ['A', 'B']]], [None, 'C', 'A', 'B']),
        ),
    ),
    (
        'shipment_route',
        'Find a route for one crate from origin to target. The unsorted scheduled legs are [trip_id, source, '
        'destination, departure, arrival]; trip IDs are distinct strings and stops are strings. Times and the '
        'transfer allowance are integer minutes. Depart origin at or after ready, then board only at the '
        'previous destination at least transfer minutes after arrival. Waiting is unrestricted. Minimize final '
        'arrival time, then total trips, then the list of trip IDs in travel order compared lexicographically. '
        'Return a dict with arrival (final time) and trips (ordered IDs), or None if unreachable. At the target '
        'already, return ready and an empty trip list. Before routing, including for a zero-leg journey, raise '
        "ValueError('invalid timetable') for negative transfer or any leg not arriving strictly after departure.",
        _SHIPMENT_ROUTE,
        _SHIPMENT_ROUTE.replace('key=lambda row: (len(row[1]), row[1])',
                                'key=lambda row: (row[0], len(row[1]), row[1])'),
        (
            (['A', 'A', 7, 4, []], {'arrival': 7, 'trips': []}),
            (['A', 'B', 5, 3, [['early', 'A', 'B', 4, 6], ['ok', 'A', 'B', 5, 9]]],
             {'arrival': 9, 'trips': ['ok']}),
            (['A', 'C', 0, 2, [['bc', 'B', 'C', 6, 9], ['ab', 'A', 'B', 1, 4]]],
             {'arrival': 9, 'trips': ['ab', 'bc']}),
            (['A', 'C', 0, 3, [['ab', 'A', 'B', 1, 4], ['bc', 'B', 'C', 6, 9]]], None),
            (['A', 'D', 0, 1, [['ab', 'A', 'B', 0, 1], ['bc', 'B', 'C', 2, 3],
                               ['ac', 'A', 'C', 1, 5], ['cd', 'C', 'D', 6, 9]]],
             {'arrival': 9, 'trips': ['ac', 'cd']}),
            (['A', 'C', 1, 0, [['z', 'A', 'B', 1, 2], ['a', 'A', 'B', 1, 4], ['b', 'B', 'C', 4, 5]]],
             {'arrival': 5, 'trips': ['a', 'b']}),
            (['A', 'C', 0, 0, [['x', 'A', 'C', 0, 8], ['a', 'A', 'B', 0, 2], ['b', 'B', 'C', 2, 7]]],
             {'arrival': 7, 'trips': ['a', 'b']}),
            (['A', 'C', 0, 0, [['z', 'A', 'C', 0, 7], ['a', 'A', 'B', 0, 2], ['b', 'B', 'C', 2, 7],
                               ['y', 'A', 'C', 4, 7]]], {'arrival': 7, 'trips': ['y']}),
            (['A', 'A', 1, 0, [['bad', 'X', 'Y', 4, 4]]], ValueError('invalid timetable')),
        ),
    ),
)
