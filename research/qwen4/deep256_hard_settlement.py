"""Settlement repairs with disjoint primary and independent control cases."""

_MATCH = '''def stl_match_deposits(deposits, bookings, day_gap, cent_gap):
    claimed = set()
    matches = []
    for booking, merchant, day, cents in sorted(bookings, key=lambda row: (row[2], row[0])):
        best = min(((abs(amt - cents), abs(d - day), d, deposit, amt)
                    for deposit, owner, d, amt in deposits
                    if deposit not in claimed and owner == merchant and (amt < 0) == (cents < 0)
                    and abs(amt - cents) <= cent_gap and abs(d - day) <= day_gap), default=None)
        if best is None:
            matches.append([booking, None, None])
        else:
            deposit, amt = best[-2:]
            claimed |= {deposit}
            matches.append([booking, deposit, amt - cents])
    remaining = [row[0] for row in sorted(deposits, key=lambda row: (row[2], row[0]))
                 if row[0] not in claimed]
    return [matches, remaining]
'''

_ROLL = '''def stl_roll_balances(opening, entries, cutoff):
    balance = {account: amount for account, amount, floor in opening}
    floors = {account: floor for account, amount, floor in opening}
    chosen = {}
    for entry in entries:
        ident, revision, posted, effective, source, destination, cents = entry
        if posted > cutoff:
            continue
        prior = chosen.get(ident)
        if prior is None or (revision, posted) > (prior[1], prior[2]):
            chosen[ident] = entry
    applied, rejected = [], []
    for ident, revision, posted, effective, source, destination, cents in sorted(
            chosen.values(), key=lambda row: (row[3], row[0])):
        if not cents or effective > cutoff:
            continue
        if balance[source] - cents < floors[source]:
            rejected.append(ident)
        else:
            balance[source] -= cents
            balance[destination] += cents
            applied.append(ident)
    return [[[a, balance[a]] for a in sorted(balance)], applied, rejected]
'''

_RESERVE = '''def stl_reserve_register(opening, events, now):
    available = dict(opening)
    settled = {account: 0 for account in available}
    held, applied = {}, []
    queue = [(e[0], 1, i) for i, e in enumerate(events) if e[0] <= now]
    queue += [(e[5] + 1, 0, i) for i, e in enumerate(events)
              if e[1] == 'open' and e[0] <= e[5] < now]
    for day, kind, i in sorted(queue):
        _, action, ident, account, cents, through = events[i]
        owner, left, until = held.get(ident, (None, 0, 0))
        if not kind:
            available[account] += left
            held[ident] = (account, 0, through)
            continue
        if action == 'open':
            if through < day or cents > available[account]:
                continue
            available[account] -= cents
            held[ident] = (account, cents, through)
        else:
            if owner != account or not left:
                continue
            if action == 'capture':
                if cents > left:
                    continue
                settled[account] += cents
                held[ident] = (account, left - cents, until)
            else:
                available[account] += left
                held[ident] = (account, 0, until)
        applied.append(i)
    balances = [[a, available[a], settled[a]] for a in sorted(available)]
    holds = [[h, *held[h]] for h in sorted(held) if held[h][1]]
    return [balances, holds, applied]
'''

_FX = '''def stl_fx_postings(lines, rates):
    rate = {currency: (num, den) for currency, num, den in rates}
    groups = {}
    result = []
    for i, (ident, batch, currency, units) in enumerate(lines):
        groups.setdefault((batch, currency), []).append((i, units * rate[currency][0]))
        result.append([ident, 0])
    for (_, currency), items in groups.items():
        den = rate[currency][1]
        exact = sum(scaled for i, scaled in items)
        target = (2 * abs(exact) + den) // (2 * den)
        if exact < 0:
            target = -target
        remaining = target
        for i, scaled in items:
            cents = scaled // den
            result[i][1] = cents
            remaining -= cents
        order = sorted(items, key=lambda item: (-(item[1] % den), lines[item[0]][0]))
        for i, scaled in order[:remaining]:
            result[i][1] += 1
    return result
'''

_CLOSE = '''def stl_close_cycle(opening, transfers):
    balance = {account: amount for account, amount, floor in opening}
    floors = {account: floor for account, amount, floor in opening}
    accounts = sorted(balance)
    outgoing = {account: [] for account in accounts}
    for i, (ident, tier, src, dst, cents) in enumerate(transfers):
        balance[src] -= cents
        balance[dst] += cents
        outgoing[src].append(i)
    for queue in outgoing.values():
        queue.sort(key=lambda i: (transfers[i][1], i), reverse=True)
    removed, rejected, cursor = [], set(), {}
    while True:
        bad = next((a for a in accounts if balance[a] < floors[a]), None)
        if bad is None:
            break
        pos = cursor.get(bad, 0)
        i = outgoing[bad][pos]
        cursor[bad] = pos + 1
        ident, tier, src, dst, cents = transfers[i]
        rejected |= {i}
        removed.append(ident)
        balance[src] += cents
        balance[dst] -= cents
    cleared = [row[0] for i, row in enumerate(transfers) if i not in rejected]
    return [[[a, balance[a]] for a in accounts], cleared, removed]
'''

_REBUILD = '''def stl_rebuild_journal(start, balance, pages, end):
    best = {}
    for i, page in sorted(enumerate(pages), key=lambda row: -row[1][0]):
        seq, rank, before, delta, after = page
        if not start < seq <= end or before + delta != after or after < 0:
            continue
        tail = best.get((seq + 1, after), (0,))[0]
        key = (seq, before)
        candidate = (tail - 1, rank, i, after)
        previous = best.get(key)
        if previous is None or candidate < previous:
            best[key] = candidate
    chosen = []
    while True:
        page = best.get((start + 1, balance))
        if page is None:
            break
        _, _, i, balance = page
        chosen.append(i)
        start += 1
    return [start, balance, chosen]
'''

PROBLEMS = (
    (
        'stl_match_deposits',
        """stl_match_deposits(deposits, bookings, day_gap, cent_gap)
Each deposit and booking is [id, merchant, day, cents]. IDs are unique strings
within each list; days are integers, cents are nonzero signed integers, and both
gaps are nonnegative integers. Process bookings in ascending (day, id). A
still-unmatched deposit is eligible if the merchant and sign agree and both
absolute differences are within the corresponding inclusive gaps. Choose the
eligible deposit with the smallest (absolute cents difference, absolute day
difference, deposit day, deposit id), then consume it. Return [matches,
unclaimed_ids], where each match row is [booking_id, deposit_id, deposit_cents -
booking_cents] or [booking_id, None, None]. Return unclaimed deposit IDs in
ascending (day, id). Do not modify the inputs.""",
        _MATCH,
        _MATCH.replace('(abs(amt - cents), abs(d - day), d, deposit, amt)',
                       '(abs(d - day), abs(amt - cents), d, deposit, amt)'),
        (
            ([[['time', 'm', 10, 103], ['exact', 'm', 12, 100], ['other', 'n', 10, 100],
               ['far', 'm', 13, 100]], [['b2', 'm', 11, 103], ['b1', 'm', 10, 100]], 2, 3],
             [[['b1', 'exact', 0], ['b2', 'time', 0]], ['other', 'far']]),
            ([[['z', 'm', 4, -70], ['a', 'm', 4, -70], ['plus', 'm', 4, 1], ['away', 'm', 6, -70]],
              [['y', 'm', 4, -69], ['x', 'm', 4, -70], ['cross', 'm', 4, -1]], 1, 2],
             [[['cross', None, None], ['x', 'a', 0], ['y', 'z', -1]], ['plus', 'away']]),
            ([[['late', 'm', 9, 21], ['early', 'm', 5, 19], ['hold', 'm', 7, 18]],
              [['late-b', 'm', 7, 20], ['a', 'm', 6, 20], ['mismatch', 'x', 7, 20]], 2, 2],
             [[['a', 'early', -1], ['late-b', 'late', 1], ['mismatch', None, None]], ['hold']]),
            ([[], [['z', 'm', -1, 100], ['b', 'm', -2, 100]], 0, 0],
             [[['b', None, None], ['z', None, None]], []]),
        ),
        (
            ([[['a', 'm', 12, 101], ['z', 'm', 8, 99]], [['b', 'm', 10, 100]], 2, 1],
             [[['b', 'z', -1]], ['a']]),
            ([[['a', 'm', 11, 20], ['b', 'm', 9, 20], ['c', 'm', 9, 20]],
              [['z', 'm', 10, 20], ['a', 'm', 10, 20]], 1, 0],
             [[['a', 'b', 0], ['z', 'c', 0]], ['a']]),
            ([[['b', 'n', 2, -6], ['z', 'n', 0, -4], ['k', 'n', 1, 5]],
              [['q', 'n', 1, -5], ['r', 'n', 2, -6]], 1, 1],
             [[['q', 'z', 1], ['r', 'b', 0]], ['k']]),
        ),
        _MATCH.replace('(abs(amt - cents), abs(d - day), d, deposit, amt)',
                       '(abs(amt - cents), abs(d - day), deposit, amt)'),
    ),
    (
        'stl_roll_balances',
        """stl_roll_balances(opening, entries, cutoff)
Each opening row is [account, balance, floor], with unique string accounts and
balance >= floor >= 0. An entry is [id, revision, posted_day, effective_day,
source, destination, cents]; IDs are strings, both accounts are known and
distinct, all numeric fields are integers, and cents are nonnegative. For each
ID among entries posted on or before cutoff, choose the highest revision, then
latest posted day, then earliest input row. Only after choosing winners, discard
any with zero cents or an effective day after cutoff. Process the rest by
ascending (effective_day, id). Apply each in full unless it would put its source
below its floor; a rejected entry changes neither account and is never retried.
Return [balances, applied_ids, rejected_ids] with [account, balance] rows in
ascending account order and both ID lists in processing order. Do not modify
the inputs.""",
        _ROLL,
        _ROLL.replace('(revision, posted) > (prior[1], prior[2])',
                      '(revision, posted) < (prior[1], prior[2])'),
        (
            ([[['Y', 2, 1], ['X', 10, 2], ['Z', 0, 0]],
              [['c', 1, 1, 3, 'Y', 'Z', 5], ['b', 1, 3, 2, 'X', 'Y', 5], ['b', 2, 3, 2, 'X', 'Y', 6],
               ['a', 1, 2, 2, 'X', 'Z', 5], ['d', 1, 4, 1, 'X', 'Z', 2]], 3],
             [[['X', 5], ['Y', 2], ['Z', 5]], ['a'], ['b', 'c']]),
            ([[['A', 9, 3], ['B', 1, 0]],
              [['x', 1, 1, 1, 'A', 'B', 5], ['x', 2, 2, 2, 'A', 'B', 0], ['y', 1, 2, 2, 'A', 'B', 6],
               ['z', 2, 4, 1, 'A', 'B', 4], ['z', 1, 3, 2, 'B', 'A', 1]], 3],
             [[['A', 4], ['B', 6]], ['y', 'z'], []]),
            ([[['B', 4, 0], ['A', 1, 0]],
              [['m', 4, 2, 2, 'B', 'A', 3], ['m', 4, 2, 1, 'A', 'B', 4], ['m', 4, 1, 1, 'A', 'B', 2],
               ['m', 5, 3, 2, 'B', 'A', 4]], 2],
             [[['A', 4], ['B', 1]], ['m'], []]),
            ([[['B', 2, 2], ['A', 0, 0]], [['m', 1, 2, 1, 'B', 'A', 1]], 1],
             [[['A', 0], ['B', 2]], [], []]),
        ),
        (
            ([[['A', 7, 1], ['B', 0, 0]],
              [['m', 1, 1, 1, 'A', 'B', 4], ['m', 2, 2, 4, 'A', 'B', 6], ['n', 1, 2, 2, 'A', 'B', 5]], 2],
             [[['A', 2], ['B', 5]], ['n'], []]),
            ([[['A', 4, 0], ['B', 2, 0]],
              [['q', 1, 2, 3, 'A', 'B', 3], ['q', 2, 3, 5, 'A', 'B', 0], ['r', 1, 3, 3, 'B', 'A', 2],
               ['r', 2, 4, 3, 'B', 'A', 1]], 3],
             [[['A', 6], ['B', 0]], ['r'], []]),
            ([[['C', 0, 0], ['B', 5, 0], ['A', 1, 0]],
              [['z', 1, 1, 1, 'B', 'A', 3], ['z', 3, 2, 4, 'B', 'C', 2], ['k', 1, 2, 2, 'A', 'C', 3],
               ['b', 1, 2, 2, 'B', 'C', 4]], 2],
             [[['A', 1], ['B', 1], ['C', 4]], ['b'], ['k']]),
        ),
        _ROLL.replace('if posted > cutoff:', 'if max(posted, effective) > cutoff:'),
    ),
    (
        'stl_reserve_register',
        """stl_reserve_register(opening, events, now)
Each opening row is [account, available] with unique string accounts and
nonnegative balances. Each event is [day, action, hold_id, account, cents,
through]; hold IDs are strings, accounts are known, and days and amounts are
integers. Process only day <= now in ascending day then input order. Before each
event and once more at now, return the remaining cents of every hold with through
strictly before that day to its owner's available balance and remove it. For
'open', the ID occurs in at most one open event and cents are positive. Open only
if through >= day and the owner has enough available; move cents from available
to the new hold. 'capture' and 'void' require a live hold owned by the stated
account and ignore the event's through. Capture requests positive cents, rejects
overdrawing the hold, and moves cents from the hold to the owner's settled total
(initially zero). Void ignores cents and returns the remainder to available.
Remove exhausted or voided holds, and ignore rejected events. Return [balances,
holds, applied_indices]. Balance rows [account, available, settled] are sorted
by account, hold rows [hold_id, owner, remaining_cents, through] by hold ID, and
applied zero-based event indices by processing order. Do not modify the inputs.""",
        _RESERVE,
        _RESERVE.replace('[(e[0], 1, i)', "[(e[0], 1 if e[1] == 'open' else 2, i)"),
        (
            ([[['b', 2], ['a', 10]],
              [[4, 'capture', 'x', 'a', 3, 0], [1, 'open', 'x', 'a', 8, 5], [2, 'capture', 'x', 'b', 1, 0],
               [2, 'open', 'y', 'a', 3, 6], [3, 'capture', 'x', 'a', 1, 0], [4, 'void', 'x', 'a', 0, 0],
               [4, 'open', 'z', 'a', 5, 6]], 4],
             [[['a', 1, 4], ['b', 2, 0]], [['z', 'a', 5, 6]], [1, 4, 0, 5, 6]]),
            ([[['a', 8]], [[0, 'open', 'x', 'a', 5, 1], [2, 'capture', 'x', 'a', 3, 0],
                          [2, 'open', 'y', 'a', 8, 4], [5, 'void', 'y', 'a', 0, 0]], 3],
             [[['a', 0, 0]], [['y', 'a', 8, 4]], [0, 2]]),
            ([[['a', 6]], [[1, 'open', 'x', 'a', 4, 3], [2, 'capture', 'x', 'a', 5, 0],
                          [2, 'capture', 'x', 'a', 4, 0], [3, 'void', 'x', 'a', 0, 0],
                          [3, 'open', 'y', 'a', 2, 2]], 4],
             [[['a', 2, 4]], [], [0, 2]]),
            ([[['a', 0], ['b', 7]], [[2, 'open', 'x', 'b', 7, 4]], 1],
             [[['a', 0, 0], ['b', 7, 0]], [], []]),
        ),
        (
            ([[['a', 10]], [[1, 'open', 'x', 'a', 8, 2], [2, 'capture', 'x', 'a', 3, 0],
                           [2, 'open', 'y', 'a', 3, 3]], 2],
             [[['a', 2, 3]], [['x', 'a', 5, 2]], [0, 1]]),
            ([[['a', 12]], [[2, 'open', 'x', 'a', 7, 2], [2, 'open', 'y', 'a', 5, 4],
                           [3, 'open', 'z', 'a', 6, 3]], 3],
             [[['a', 1, 0]], [['y', 'a', 5, 4], ['z', 'a', 6, 3]], [0, 1, 2]]),
            ([[['a', 8]], [[1, 'open', 'x', 'a', 8, 3], [2, 'capture', 'x', 'a', 3, 0],
                          [3, 'void', 'x', 'a', 0, 0]], 3],
             [[['a', 5, 3]], [], [0, 1, 2]]),
        ),
        _RESERVE.replace('e[5] + 1', 'e[5]').replace('e[0] <= e[5] < now', 'e[0] < e[5] <= now')
                .replace('through < day', 'through <= day'),
    ),
    (
        'stl_fx_postings',
        """stl_fx_postings(lines, rates)
Each line is [id, batch, currency, units], with globally unique string IDs,
string batches and currencies, and signed integer units. Each used currency
has one [currency, numerator, denominator] rate with both numbers positive
integers. Reconcile independently per (batch, currency), using exact arithmetic.
Each line's exact cents are units times numerator divided by denominator. The
group's target is its exact total rounded to the closest integer, with exact
halves away from zero. Start each line at its mathematical floor (toward
negative infinity). Distribute the difference between the target and the sum of
floors by giving one extra cent each to the lines with largest fractional
remainder, breaking ties by ascending line ID. Return [id, integer_cents] rows
in original line order. Do not modify the inputs.""",
        _FX,
        _FX.replace('(-(item[1] % den),', '(item[1] % den,'),
        (
            ([[['z', 'B', 'X', 1], ['a', 'B', 'X', 1], ['m', 'B', 'X', 1]], [['X', 1, 3]]],
             [['z', 0], ['a', 1], ['m', 0]]),
            ([[['n', 'B', 'X', -1], ['p', 'B', 'X', 2], ['x', 'B', 'Y', 1], ['q', 'C', 'X', 1],
               ['r', 'B', 'Y', -1]], [['X', 2, 3], ['Y', 3, 2]]],
             [['n', 0], ['p', 1], ['x', 1], ['q', 1], ['r', -1]]),
            ([[['u', 'B', 'X', -4], ['v', 'B', 'X', -1], ['w', 'B', 'X', 1]], [['X', 1, 3]]],
             [['u', -1], ['v', 0], ['w', 0]]),
            ([[['b', 'D', 'X', 1], ['a', 'C', 'X', 1], ['i', 'D', 'Y', -3]], [['X', 1, 2], ['Y', 2, 1]]],
             [['b', 1], ['a', 1], ['i', -6]]),
        ),
        (
            ([[['z', 'B', 'X', -1], ['a', 'B', 'X', -2]], [['X', 1, 2]]], [['z', -1], ['a', -1]]),
            ([[['c', 'B', 'X', -3], ['d', 'B', 'X', 1], ['a', 'C', 'X', -2]], [['X', 3, 4]]],
             [['c', -2], ['d', 0], ['a', -2]]),
            ([[['q', 'B', 'X', 2], ['f', 'B', 'X', -9], ['z', 'C', 'X', 1], ['f2', 'C', 'X', -5]],
              [['X', 1, 2]]], [['q', 1], ['f', -5], ['z', 0], ['f2', -2]]),
        ),
        _FX.replace('target = (2 * abs(exact) + den) // (2 * den)\n        if exact < 0:\n            target = -target',
                    'target = (2 * exact + den) // (2 * den)'),
    ),
    (
        'stl_close_cycle',
        """stl_close_cycle(opening, transfers)
Each opening row is [account, balance, floor], with unique string accounts and
integer balance >= floor >= 0. Each transfer is [id, tier, source, destination,
cents], with unique string IDs, integer tier, distinct known accounts and
positive integer cents. Tentatively include all transfers. Compute simultaneous
closing balances (opening minus included outgoing plus included incoming). If
every account meets its floor, clear all included transfers and stop. Otherwise
pick the lexicographically smallest account below its floor. Remove exactly one
of its still-included outgoing transfers: largest tier number first, latest
input position to break a tier tie. Never re-add a removed transfer. Recompute
all closing balances before choosing any further removal. Return [balances,
cleared_ids, removed_ids] with [account, balance] rows in ascending account
order, cleared IDs in input order and removed IDs in removal order. Do not
modify the inputs.""",
        _CLOSE,
        _CLOSE.replace('for a in accounts if balance[a] < floors[a]',
                       'for a in reversed(accounts) if balance[a] < floors[a]'),
        (
            ([[['A', 2, 1], ['B', 1, 1], ['C', 1, 0]],
              [['x', 2, 'A', 'B', 5], ['y', 1, 'B', 'C', 4], ['z', 1, 'C', 'A', 3], ['w', 1, 'A', 'C', 1]]],
             [[['A', 1], ['B', 1], ['C', 2]], ['w'], ['x', 'y', 'z']]),
            ([[['A', 0, 0], ['B', 0, 0], ['C', 0, 0]], [['x', 1, 'B', 'C', 2], ['y', 1, 'A', 'B', 1]]],
             [[['A', 0], ['B', 0], ['C', 0]], [], ['y', 'x']]),
            ([[['C', 1, 1], ['A', 0, 0], ['B', 0, 0]],
              [['a', 8, 'A', 'B', 10], ['b', 3, 'B', 'A', 10], ['c', 1, 'C', 'B', 1], ['d', 2, 'B', 'C', 1]]],
             [[['A', 0], ['B', 0], ['C', 1]], ['a', 'b', 'c', 'd'], []]),
            ([[['a', 8, 3], ['b', 2, 0], ['c', 0, 0]],
              [['x', 2, 'a', 'b', 4], ['y', 3, 'a', 'c', 3], ['z', 1, 'b', 'a', 1]]],
             [[['a', 5], ['b', 5], ['c', 0]], ['x', 'z'], ['y']]),
        ),
        (
            ([[['a', 6, 1], ['b', 0, 0], ['c', 0, 0]],
              [['z', 2, 'a', 'b', 4], ['a', 2, 'a', 'c', 4], ['high', 1, 'a', 'b', 1]]],
             [[['a', 1], ['b', 5], ['c', 0]], ['z', 'high'], ['a']]),
            ([[['a', 2, 0], ['b', 0, 0], ['c', 0, 0]],
              [['z', 1, 'a', 'b', 2], ['a', 1, 'a', 'c', 2], ['r', 0, 'b', 'a', 1], ['s', 0, 'c', 'b', 1]]],
             [[['a', 1], ['b', 1], ['c', 0]], ['z', 'r'], ['a', 's']]),
            ([[['a', 0, 0], ['b', 0, 0], ['c', 0, 0]],
              [['z', 1, 'a', 'b', 1], ['a', 1, 'a', 'c', 1], ['back', 0, 'b', 'a', 1]]],
             [[['a', 0], ['b', 0], ['c', 0]], ['z', 'back'], ['a']]),
        ),
        _CLOSE.replace('(transfers[i][1], i)', '(transfers[i][1], transfers[i][0])'),
    ),
    (
        'stl_rebuild_journal',
        """stl_rebuild_journal(start, balance, pages, end)
The checkpoint has integer sequence start and nonnegative integer balance;
end >= start is the last admissible sequence. Each page is [sequence,
source_rank, before, delta, after] of integers. A page is valid only when
before + delta == after and after >= 0. Starting at the checkpoint, a path may
append a valid page exactly one sequence later whose before equals the current
balance, taking after as its next balance. Never skip a sequence or pass end.
Choose a path with the most pages; among equally long paths, compare their lists
of (source_rank, original zero-based page index) pairs lexicographically,
smallest first. Return [last_sequence, last_balance, chosen_indices] with
indices in path order, retaining the checkpoint values if no page is chosen.
Do not modify the inputs.""",
        _REBUILD,
        _REBUILD.replace('candidate < previous', 'candidate[1:3] < previous[1:3]'),
        (
            ([10, 100, [[12, 1, 103, 3, 106], [11, 0, 100, 2, 102], [11, 4, 100, 3, 103],
                        [13, 0, 106, -2, 104], [12, 0, 102, 5, 108], [12, 0, 102, 1, 104]], 13],
             [13, 104, [2, 0, 3]]),
            ([0, 5, [[1, 1, 5, 0, 5], [1, 0, 5, -4, 1], [2, 2, 5, -1, 4], [2, 9, 1, 1, 2],
                     [4, 0, 2, 1, 3], [3, 0, 4, -5, -1], [3, 0, 2, 0, 99]], 3],
             [2, 2, [1, 3]]),
            ([3, 0, [[4, 2, 0, 1, 1], [4, 3, 0, 2, 2], [5, 4, 1, 4, 5], [5, 0, 2, 3, 5],
                     [6, 0, 5, 5, 10], [3, 0, 0, 9, 9]], 5], [5, 5, [0, 2]]),
            ([2, 9, [[2, 0, 9, 0, 9], [4, 0, 9, 3, 12], [3, 0, 8, 2, 10]], 5], [2, 9, []]),
        ),
        (
            ([0, 1, [[1, 2, 1, 4, 5], [1, 2, 1, 5, 6], [2, 0, 6, 0, 6], [2, 9, 5, 2, 7]], 2],
             [2, 7, [0, 3]]),
            ([3, 3, [[5, 1, 4, 3, 7], [4, 1, 3, 1, 4], [5, 1, 4, -3, 1], [4, 0, 3, -4, -1]], 5],
             [5, 7, [1, 0]]),
            ([4, 10, [[5, 0, 10, 1, 11], [5, 0, 10, 1, 11], [6, 0, 11, 1, 12]], 5], [5, 11, [0]]),
        ),
        _REBUILD.replace('candidate < previous',
                         '(candidate[0], candidate[1], -candidate[2]) < (previous[0], previous[1], -previous[2])'),
    ),
)
