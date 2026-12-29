"""Original virtual library circulation policies and repair controls."""

FILES = {
    'checkout_limits.py': '''\
# Concurrent physical loans per card, counted separately by collection.
GENERAL_CONCURRENT_LOANS = 30
NEW_RELEASE_CONCURRENT_LOANS = 4
FEATURED_CONCURRENT_LOANS = 2
MEDIA_CONCURRENT_LOANS = 12
EQUIPMENT_CONCURRENT_LOANS = 1
INTERLIBRARY_CONCURRENT_LOANS = 5
''',
    'loan_terms.py': '''\
# Initial loan terms in calendar days; use the copy's collection.
STANDARD_LOAN_DAYS = 21
NEW_RELEASE_LOAN_DAYS = 14
PERIODICAL_LOAN_DAYS = 7
MEDIA_LOAN_DAYS = 14
EQUIPMENT_LOAN_DAYS = 3
LARGE_PRINT_LOAN_DAYS = 28
''',
    'renewal_horizons.py': '''\
# Renewal horizons are counted from original checkout; renewals do not reset them.
STANDARD_RENEWAL_HORIZON_DAYS = STANDARD_LOAN_DAYS * 3
PARTNER_RENEWAL_HORIZON_DAYS = STANDARD_LOAN_DAYS * 2
BOOK_CLUB_RENEWAL_HORIZON_DAYS = STANDARD_LOAN_DAYS * 4
''',
    'hold_limits.py': '''\
# Active requests count before assignment and while a copy waits for pickup.
GENERAL_ACTIVE_HOLDS = 15
NEW_RELEASE_ACTIVE_HOLDS = 3
FEATURED_ACTIVE_HOLDS = 1
EQUIPMENT_ACTIVE_HOLDS = 1
PARTNER_ACTIVE_HOLDS = 5
MAX_HOLD_PAUSE_DAYS = 60
''',
    'hold_review.py': '''\
# Calendar-day intervals for staff review of stuck requests at each stage.
HOLD_WAIT_REVIEW_DAYS = 7
HOLD_ASSIGNMENT_REVIEW_DAYS = 2
HOLD_TRANSFER_REVIEW_DAYS = 4
PARTNER_REQUEST_REVIEW_DAYS = 14
PAUSED_REQUEST_REVIEW_DAYS = 30
''',
    'hold_priority.py': '''\
# Remote requests become peers of local requests after a wait in the queue.
HOLD_PRIORITY_AGING_DAYS = HOLD_WAIT_REVIEW_DAYS * 2
PARTNER_PRIORITY_AGING_DAYS = HOLD_WAIT_REVIEW_DAYS * 3
BOOK_CLUB_PRIORITY_AGING_DAYS = HOLD_WAIT_REVIEW_DAYS * 4
''',
    'pickup_windows.py': '''\
# Shelf time begins on the day a hold becomes ready, not when it was requested.
PICKUP_WINDOW_DAYS = 7
EQUIPMENT_PICKUP_WINDOW_DAYS = 3
FEATURED_PICKUP_WINDOW_DAYS = 4
PARTNER_PICKUP_WINDOW_DAYS = 10
MAX_PICKUP_EXTENSION_DAYS = 5
''',
    'return_inspection.py': '''\
# Labels for condition review and the limit on unattended drop-box items.
SHELF_CONDITION_LABEL = "shelve"
DAMAGE_CONDITION_LABEL = "repair"
MISSING_PART_LABEL = "missing part"
LIQUID_DAMAGE_LABEL = "water damage"
DROP_BOX_ITEM_LIMIT = 12
''',
}

PROBLEMS = (
    ('lib_due_digest',
     'Build a due-date digest. loans is a list of [loan_id, card_id, due_day, returned] rows; '
     'loan IDs are unique, both IDs are nonempty strings, and returned is boolean. '
     'due_day, today and days_ahead are nonnegative integer calendar-day values. '
     'Include every unreturned loan due on or before today + days_ahead, including overdue loans. '
     'Return a list of [card_id, loan_ids] lists in ascending card ID order, omitting empty cards. '
     'Each loan_ids list is ordered by due day ascending, then by loan ID ascending. '
     'Compare IDs lexicographically and case-sensitively.',
     '''\
def lib_due_digest(loans, today, days_ahead):
    by_card = {}
    for loan, card, due, returned in loans:
        if not returned and due <= today + days_ahead:
            by_card.setdefault(card, []).append([due, loan])
    return [[card, [loan for _, loan in sorted(by_card[card])]]
            for card in sorted(by_card)]
''',
     '''\
def lib_due_digest(loans, today, days_ahead):
    by_card = {}
    for loan, card, due, returned in loans:
        if not returned and today <= due <= today + days_ahead:
            by_card.setdefault(card, []).append([due, loan])
    return [[card, [loan for _, loan in sorted(by_card[card], key=lambda row: row[0])]]
            for card in sorted(by_card)]
''',
     (([[['d', 'b', 12, False], ['q', 'a', 13, False], ['a', 'b', 10, False],
         ['x', 'a', 11, True], ['t', 'c', 14, False]], 10, 3], [['a', ['q']], ['b', ['a', 'd']]]),
      ([[['y', 'b', 4, False], ['x', 'a', 11, False], ['z', 'b', 10, False]], 10, 0],
       [['b', ['y', 'z']]]),
      ([[], 2, 0], []),
      ([[['old', 'a', 1, True], ['future', 'a', 6, False]], 3, 2], [])),
     (([[['l9', 'B', 4, False], ['l2', 'B', 4, False], ['l1', 'B', 2, False],
         ['l4', 'A', 4, False]], 4, 0], [['A', ['l4']], ['B', ['l1', 'l2', 'l9']]]),
      ([[['late', 'x', 0, False], ['tie1', 'y', 6, True], ['tie2', 'y', 6, False],
         ['end', 'y', 7, False]], 5, 1], [['x', ['late']], ['y', ['tie2']]]),
      ([[['l3', 'p', 7, False], ['l2', 'p', 7, False], ['late', 'p', 10, False]], 6, 1],
       [['p', ['l2', 'l3']]])),
     '''\
def lib_due_digest(loans, today, days_ahead):
    by_card = {}
    for loan, card, due, returned in loans:
        if not returned and due <= today + days_ahead:
            by_card.setdefault(card, []).append([due, loan])
    return [[card, [loan for _, loan in sorted(by_card[card], key=lambda row: row[0])]]
            for card in sorted(by_card)]
'''),
    ('lib_reconcile_returns',
     'Reconcile a batch of scanned returns. loans is a list of [copy_id, loan_id] pairs for open loans, '
     'with each copy ID and each loan ID unique. scans is a chronological list of [copy_id, damaged] '
     'pairs; damaged is boolean, and copies can be scanned repeatedly. IDs are nonempty strings '
     'compared case-sensitively. Ignore scans of copies with no open loan. In order of first scan, '
     'return one [loan_id, disposition] list per scanned open loan. Disposition is "repair" if any '
     'scan for the copy flagged it as damaged, otherwise "shelve".',
     '''\
def lib_reconcile_returns(loans, scans):
    open_by_copy = dict(loans)
    found = {}
    for copy, damaged in scans:
        if copy in open_by_copy:
            found[copy] = found.get(copy, False) or damaged
    return [[open_by_copy[copy], "repair" if damaged else "shelve"]
            for copy, damaged in found.items()]
''',
     '''\
def lib_reconcile_returns(loans, scans):
    open_by_copy = dict(loans)
    found = {}
    for copy, damaged in scans:
        if copy in open_by_copy:
            found[copy] = damaged
    return [[open_by_copy[copy], "repair" if found[copy] else "shelve"]
            for copy in sorted(found)]
''',
     (([[['a', 'L1'], ['z', 'L2']], [['z', False], ['a', True]]],
       [['L2', 'shelve'], ['L1', 'repair']]),
      ([[['blue', 'L3'], ['red', 'L4']], [['green', True], ['blue', False], ['blue', True]]],
       [['L3', 'repair']]),
      ([[], [['lost', False]]], []),
      ([[['blue', 'L5']], []], [])),
     (([[['spine', 'S'], ['pages', 'P']], [['spine', True], ['pages', False], ['spine', False]]],
       [['S', 'repair'], ['P', 'shelve']]),
      ([[['case', 'C']], [['other', True], ['case', False], ['case', False]]], [['C', 'shelve']]),
      ([[['atlas', 'R1'], ['index', 'R2']],
        [['index', False], ['atlas', True], ['atlas', False], ['index', True], ['index', False]]],
       [['R2', 'repair'], ['R1', 'repair']])),
     '''\
def lib_reconcile_returns(loans, scans):
    open_by_copy = dict(loans)
    found = {}
    for copy, damaged in scans:
        if copy in open_by_copy:
            found[copy] = damaged
    return [[open_by_copy[copy], "repair" if damaged else "shelve"]
            for copy, damaged in found.items()]
'''),
    ('lib_checkout_new',
     'Plan a checkout of new releases for an eligible card. active is the nonnegative integer count '
     'of its active new-release loans. scans is a chronological list of [copy_id, status] pairs, with '
     'nonempty case-sensitive string IDs and status "available", "reserved", or "repair". '
     'The first scan for a copy is authoritative; ignore subsequent scans even if the first was '
     'ineligible. Return a list of eligible copy IDs (status "available") in first-scan order, '
     'admitting only as many as fit under NEW_RELEASE_CONCURRENT_LOANS including active loans. '
     'Return an empty list if no capacity remains, including if active exceeds the limit.',
     '''\
def lib_checkout_new(active, scans):
    remaining = max(0, 4 - active)
    accepted = []
    seen = set()
    for copy, status in scans:
        if len(accepted) == remaining:
            break
        if copy in seen:
            continue
        seen.add(copy)
        if status == "available":
            accepted.append(copy)
    return accepted
''',
     '''\
def lib_checkout_new(active, scans):
    remaining = max(0, 2 - active)
    accepted = []
    seen = set()
    for copy, status in scans:
        if len(accepted) == remaining:
            break
        if status == "available" and copy not in seen:
            seen.add(copy)
            accepted.append(copy)
    return accepted
''',
     (([1, [['d', 'available'], ['c', 'available'], ['b', 'available'], ['a', 'available']]],
       ['d', 'c', 'b']),
      ([3, [['red', 'reserved'], ['green', 'available'], ['blue', 'available']]], ['green']),
      ([7, [['blue', 'available']]], []),
      ([0, [['v', 'available'], ['v', 'repair'], ['w', 'repair'], ['x', 'available']]], ['v', 'x'])),
     (([2, [['h', 'reserved'], ['h', 'available'], ['b', 'available'], ['a', 'available']]],
       ['b', 'a']),
      ([0, [['t', 'repair'], ['z', 'available'], ['t', 'available'], ['z', 'available']]], ['z']),
      ([4, [['oak', 'available'], ['ash', 'available']]], [])),
     '''\
def lib_checkout_new(active, scans):
    remaining = max(0, 4 - active)
    accepted = []
    seen = set()
    for copy, status in scans:
        if len(accepted) == remaining:
            break
        if status == "available" and copy not in seen:
            seen.add(copy)
            accepted.append(copy)
    return accepted
'''),
    ('lib_expire_holds',
     'List standard pickup holds that have expired. holds is a list of '
     '[hold_id, ready_day, extension_days, status] rows with unique nonempty string IDs and status '
     '"ready", "collected", "canceled", or "paused". today, ready_day and approved extension_days '
     'are nonnegative integers. Only consider status "ready". The first expired day is ready_day '
     'plus PICKUP_WINDOW_DAYS plus extension_days. Return the IDs already expired as of today, '
     'including holds first expired today, in ascending first-expired-day order; break ties by '
     'case-sensitive lexicographic hold ID.',
     '''\
def lib_expire_holds(holds, today):
    expired = []
    for hold, ready, extension, status in holds:
        deadline = ready + 7 + extension
        if status == "ready" and today >= deadline:
            expired.append([deadline, hold])
    return [hold for _, hold in sorted(expired)]
''',
     '''\
def lib_expire_holds(holds, today):
    expired = []
    for hold, ready, extension, status in holds:
        deadline = ready + 3 + extension
        if status == "ready" and today > deadline:
            expired.append([deadline, hold])
    return [hold for _, hold in sorted(expired)]
''',
     (([[['late', 10, 2, 'ready'], ['early', 8, 1, 'ready'], ['pending', 18, 0, 'ready'],
         ['done', 0, 0, 'collected']], 21], ['early', 'late']),
      ([[['reserve', 17, 0, 'ready'], ['tomorrow', 22, 0, 'ready']], 21], []),
      ([[['m', 12, 2, 'ready'], ['q', 13, 0, 'ready'], ['a', 14, 0, 'ready']], 25], ['q', 'a', 'm']),
      ([[], 0], [])),
     (([[['x', 4, 0, 'ready']], 11], ['x']),
      ([[['z', 6, 3, 'ready'], ['a', 7, 2, 'ready'], ['next', 8, 2, 'ready']], 16], ['a', 'z']),
      ([[['collected', 0, 0, 'collected'], ['canceled', 13, 0, 'canceled'], ['open', 12, 0, 'ready'],
         ['older', 4, 0, 'paused']], 20], ['open'])),
     '''\
def lib_expire_holds(holds, today):
    expired = []
    for hold, ready, extension, status in holds:
        deadline = ready + 7 + extension
        if status == "ready" and today > deadline:
            expired.append([deadline, hold])
    return [hold for _, hold in sorted(expired)]
'''),
    ('lib_renew_due',
     'Compute the due day after a renewal request for a standard loan. All arguments are nonnegative '
     'integers. checkout_day is the original checkout, due_day is the current due day, and today '
     'and due_day are both at or after checkout_day. extension_days is the requested extra term; '
     'competing_holds is the number of other cards waiting for the title. Return due_day unchanged '
     'if there is a competing hold or today is past due_day (renewing on the due day is allowed). '
     'Otherwise add extension_days to due_day but cap the new due day at checkout_day plus '
     'STANDARD_RENEWAL_HORIZON_DAYS. Never shorten an existing loan, even if its due day is already '
     'beyond the cap.',
     '''\
def lib_renew_due(checkout_day, due_day, today, extension_days, competing_holds):
    if competing_holds or today > due_day:
        return due_day
    return max(due_day, min(due_day + extension_days, checkout_day + 63))
''',
     '''\
def lib_renew_due(checkout_day, due_day, today, extension_days, competing_holds):
    if competing_holds or today > due_day:
        return due_day
    return min(due_day + extension_days, checkout_day + 42)
''',
     (([4, 29, 25, 7, 0], 36),
      ([10, 62, 60, 21, 0], 73),
      ([2, 31, 20, 7, 2], 31),
      ([0, 16, 17, 14, 0], 16),
      ([34, 56, 56, 7, 0], 63)),
     (([5, 81, 73, 4, 0], 81),
      ([12, 75, 75, 22, 0], 75),
      ([100, 170, 170, 1, 1], 170)),
     '''\
def lib_renew_due(checkout_day, due_day, today, extension_days, competing_holds):
    if competing_holds or today > due_day:
        return due_day
    return min(due_day + extension_days, checkout_day + 63)
'''),
    ('lib_rank_holds',
     'Rank active requests for one title when a copy becomes available at pickup_branch. requests '
     'is a list of [hold_id, branch, request_day, paused] rows. IDs are unique nonempty strings, '
     'branch and pickup_branch are nonempty strings, paused is boolean, and request_day and today '
     'are nonnegative integer days with request_day <= today. Exclude paused requests. First rank '
     'all requests at pickup_branch and all other requests aged at least HOLD_PRIORITY_AGING_DAYS '
     'as one preferred tier; all remaining requests form a lower tier. In each tier rank by request '
     'day ascending, then hold ID ascending. Return only the ordered list of hold IDs. Branch '
     'comparisons and lexicographic ID order are case-sensitive.',
     '''\
def lib_rank_holds(requests, today, pickup_branch):
    ranked = []
    for hold, branch, requested, paused in requests:
        if not paused:
            preferred = branch == pickup_branch or today - requested >= 14
            ranked.append([not preferred, requested, hold])
    return [hold for _, _, hold in sorted(ranked)]
''',
     '''\
def lib_rank_holds(requests, today, pickup_branch):
    ranked = []
    for hold, branch, requested, paused in requests:
        if not paused:
            preferred = branch == pickup_branch or today - requested >= 10
            ranked.append([not preferred, requested, hold])
    return [hold for _, _, hold in sorted(ranked, key=lambda row: row[:2])]
''',
     (([[['short', 'east', 15, False], ['home', 'north', 18, False], ['old', 'east', 3, False],
         ['paused', 'north', 0, True]], 20, 'north'], ['old', 'home', 'short']),
      ([[['remote', 'west', 8, False], ['local', 'main', 17, False], ['another', 'west', 13, False]],
        20, 'main'], ['local', 'remote', 'another']),
      ([[['batch', 'east', 6, False], ['local', 'north', 15, False], ['overnight', 'east', 19, False]],
        20, 'north'], ['batch', 'local', 'overnight']),
      ([[['waiting', 'main', 0, True]], 31, 'main'], [])),
     (([[['Z', 'west', 6, False], ['A', 'north', 6, False], ['B', 'west', 5, False],
         ['C', 'west', 7, False]], 20, 'north'], ['B', 'A', 'Z', 'C']),
      ([[['r9', 'east', 5, False], ['r2', 'west', 5, False], ['h', 'north', 6, False],
         ['paused', 'north', 0, True]], 8, 'north'], ['h', 'r2', 'r9']),
      ([[['r9', 'east', 15, False], ['r2', 'west', 14, False]], 15, 'main'], ['r2', 'r9'])),
     '''\
def lib_rank_holds(requests, today, pickup_branch):
    ranked = []
    for hold, branch, requested, paused in requests:
        if not paused:
            preferred = branch == pickup_branch or today - requested >= 14
            ranked.append([not preferred, requested, hold])
    return [hold for _, _, hold in sorted(ranked, key=lambda row: row[:2])]
'''),
)

REQUIRED = {
    'lib_due_digest': (),
    'lib_reconcile_returns': (),
    'lib_checkout_new': ('checkout_limits.py',),
    'lib_expire_holds': ('pickup_windows.py',),
    'lib_renew_due': ('loan_terms.py', 'renewal_horizons.py'),
    'lib_rank_holds': ('hold_review.py', 'hold_priority.py'),
}
