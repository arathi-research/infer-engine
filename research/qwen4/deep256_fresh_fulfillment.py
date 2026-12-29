"""Independent warehouse fulfillment repairs with public and holdout cases."""

PROBLEMS = (
    (
        'ful_allocate_lots',
        """ful_allocate_lots(orders, lots) allocates stock for a single SKU.
Each lot is [lot_id, expiry_day, units_on_hand]. Each order is
[order_id, requested_units, earliest_expiry_day, full_only]. IDs are unique
strings within each list, days are integers, lot quantities are nonnegative,
and requested quantities are positive integers. Process orders in input order.
A lot is eligible if its expiry day is at least the order's earliest expiry day.
Draw from eligible lots in ascending (expiry_day, lot_id) order, skipping empty
lots. Deplete inventory across orders. If a full_only order cannot be filled,
leave all of its would-be stock available to later orders and report no picks.
Other orders can take any available amount up to the request. Return one row
[order_id, [[lot_id, units_taken], ...], units_unfilled] per order, preserving
order and pick order and omitting zero picks. Do not modify the inputs.""",
        '''def ful_allocate_lots(orders, lots):
    priority = sorted(lots, key=lambda lot: (lot[1], lot[0]))
    balance = {lot: units for lot, expiry, units in lots}
    result = []
    for order, demand, threshold, full_only in orders:
        left = demand
        picks = []
        for lot, expiry, units in priority:
            if expiry < threshold:
                continue
            take = min(left, balance[lot])
            if take:
                picks.append([lot, take])
                left -= take
                if not left:
                    break
        if left and full_only:
            result.append([order, [], demand])
        else:
            for lot, take in picks:
                balance[lot] -= take
            result.append([order, picks, left])
    return result
''',
        '''def ful_allocate_lots(orders, lots):
    priority = sorted(lots, key=lambda lot: (-lot[2], lot[0]))
    balance = {lot: units for lot, expiry, units in lots}
    result = []
    for order, demand, threshold, full_only in orders:
        left = demand
        picks = []
        for lot, expiry, units in priority:
            if expiry < threshold:
                continue
            take = min(left, balance[lot])
            if take:
                balance[lot] -= take
                picks.append([lot, take])
                left -= take
                if not left:
                    break
        result.append([order, [], demand] if left and full_only else [order, picks, left])
    return result
''',
        (
            ([[['o1', 4, 8, False], ['o2', 4, 9, False]],
              [['late', 18, 8], ['z', 8, 3], ['a', 8, 2], ['dust', 7, 1]]],
             [['o1', [['a', 2], ['z', 2]], 0], ['o2', [['late', 4]], 0]]),
            ([[['partial', 4, 10, False], ['whole', 2, 9, True], ['too-big', 4, 9, True]],
              [['b', 10, 2], ['c', 12, 1], ['x', 9, 4]]],
             [['partial', [['b', 2], ['c', 1]], 1], ['whole', [['x', 2]], 0], ['too-big', [], 4]]),
            ([[['n1', 1, 5, True], ['n2', 3, 6, False]],
              [['empty', 4, 0], ['sealed', 5, 6], ['old', 3, 2]]],
             [['n1', [['sealed', 1]], 0], ['n2', [], 3]]),
            ([[['express', 1, 15, False], ['bulk', 9, 15, True]], []],
             [['express', [], 1], ['bulk', [], 9]]),
            ([[['w1', 3, 14, True], ['w2', 3, 14, False]], [['b', 14, 2], ['a', 14, 3], ['c', 16, 1]]],
             [['w1', [['a', 3]], 0], ['w2', [['b', 2], ['c', 1]], 0]]),
        ),
        (
            ([[['too-big', 5, 7, True], ['next', 3, 7, False]], [['old', 7, 1], ['good', 8, 2]]],
             [['too-big', [], 5], ['next', [['old', 1], ['good', 2]], 0]]),
            ([[['fresh', 4, 20, True], ['mixed', 6, 10, True], ['fresh-small', 2, 20, True], ['last', 4, 10, False]],
              [['east', 10, 2], ['west', 20, 3]]],
             [['fresh', [], 4], ['mixed', [], 6], ['fresh-small', [['west', 2]], 0],
              ['last', [['east', 2], ['west', 1]], 1]]),
            ([[['first', 2, 9, False], ['failed', 4, 12, True], ['next', 5, 9, True]],
              [['red', 9, 4], ['blue', 12, 2], ['amber', 12, 1]]],
             [['first', [['red', 2]], 0], ['failed', [], 4], ['next', [['red', 2], ['amber', 1], ['blue', 2]], 0]]),
        ),
        '''def ful_allocate_lots(orders, lots):
    priority = sorted(lots, key=lambda lot: (lot[1], lot[0]))
    balance = {lot: units for lot, expiry, units in lots}
    result = []
    for order, demand, threshold, full_only in orders:
        left = demand
        picks = []
        for lot, expiry, units in priority:
            if expiry < threshold:
                continue
            take = min(left, balance[lot])
            if take:
                balance[lot] -= take
                picks.append([lot, take])
                left -= take
                if not left:
                    break
        result.append([order, [], demand] if left and full_only else [order, picks, left])
    return result
''',
    ),
    (
        'ful_substitute_bundles',
        """ful_substitute_bundles(requests, stock) fills a batch with approved substitutions.
Stock maps SKU strings to nonnegative whole units; a missing SKU has zero stock.
Each request is [request_id, exact_sku, requested_units, alternatives], where
request IDs are unique strings, requested_units is a positive integer, and
alternatives is an ordered list of [sku, pack_size] with distinct non-exact SKUs
and positive integer pack sizes. First fill exact matches for ALL requests in
input order, one stock unit per requested unit. Then process unmet requests in
input order. For each, exhaust each alternative as far as supply and remaining
demand allow before trying the next. A pack_size is the number of physical
units of that alternative needed to replace ONE requested unit; do not take a
partial pack. More than one alternative may contribute to a request. All picks
consume shared stock. Return [request_id, [[sku, physical_units_taken], ...],
requested_units_unfilled] per request, in input order, with the exact pick first
if present, then alternative picks in preference order. Omit zero picks.
Do not modify the inputs.""",
        '''def ful_substitute_bundles(requests, stock):
    balance = stock.copy()
    result = []
    for request, exact, demand, options in requests:
        take = min(demand, balance.get(exact, 0))
        if take:
            balance[exact] -= take
        result.append([request, [[exact, take]] if take else [], demand - take])
    for request, row in zip(requests, result):
        for sku, pack in request[3]:
            if not row[2]:
                break
            bundles = min(row[2], balance.get(sku, 0) // pack)
            if bundles:
                taken = bundles * pack
                balance[sku] -= taken
                row[1].append([sku, taken])
                row[2] -= bundles
    return result
''',
        '''def ful_substitute_bundles(requests, stock):
    balance = stock.copy()
    result = []
    for request, exact, demand, options in requests:
        take = min(demand, balance.get(exact, 0))
        if take:
            balance[exact] -= take
        picks = [[exact, take]] if take else []
        left = demand - take
        for sku, pack in options:
            if not left:
                break
            bundles = min(left, balance.get(sku, 0) // pack)
            if bundles:
                taken = bundles * pack
                balance[sku] -= taken
                picks.append([sku, taken])
                left -= bundles
        result.append([request, picks, left])
    return result
''',
        (
            ([[['r1', 'oat', 3, [['soy', 1]]], ['r2', 'soy', 2, []]], {'oat': 1, 'soy': 3}],
             [['r1', [['oat', 1], ['soy', 1]], 1], ['r2', [['soy', 2]], 0]]),
            ([[['r1', 'tea', 3, [['herb', 2], ['fruit', 1]]]], {'tea': 1, 'herb': 4, 'fruit': 9}],
             [['r1', [['tea', 1], ['herb', 4]], 0]]),
            ([[['r1', 'coffee', 2, [['chicory', 3], ['cocoa', 2]]]], {'chicory': 2, 'cocoa': 5}],
             [['r1', [['cocoa', 4]], 0]]),
            ([[['r1', 'rice', 2, []], ['r2', 'rice', 2, []]], {'rice': 3}],
             [['r1', [['rice', 2]], 0], ['r2', [['rice', 1]], 1]]),
            ([[['r1', 'lime', 2, [['lemon', 2]]], ['r2', 'lime', 2, [['lemon', 1]]]], {'lemon': 5}],
             [['r1', [['lemon', 4]], 0], ['r2', [['lemon', 1]], 1]]),
        ),
        (
            ([[['r1', 'bean', 5, [['lentil', 2], ['pea', 3]]]], {'bean': 1, 'lentil': 5, 'pea': 7}],
             [['r1', [['bean', 1], ['lentil', 4], ['pea', 6]], 0]]),
            ([[['r1', 'snack', 4, [['crisp', 2], ['nut', 1]]], ['r2', 'nut', 2, []]], {'crisp': 4, 'nut': 3}],
             [['r1', [['crisp', 4], ['nut', 1]], 1], ['r2', [['nut', 2]], 0]]),
            ([[['r1', 'vial', 3, [['amp', 2], ['tube', 1]]], ['r2', 'vial', 1, [['amp', 3], ['tube', 1]]]],
              {'amp': 3, 'tube': 2}],
             [['r1', [['amp', 2], ['tube', 2]], 0], ['r2', [], 1]]),
        ),
        '''def ful_substitute_bundles(requests, stock):
    balance = stock.copy()
    result = []
    for request, exact, demand, options in requests:
        take = min(demand, balance.get(exact, 0))
        if take:
            balance[exact] -= take
        result.append([request, [[exact, take]] if take else [], demand - take])
    for request, row in zip(requests, result):
        for sku, pack in request[3]:
            if not row[2]:
                break
            bundles = min(row[2], balance.get(sku, 0) // pack)
            if bundles:
                taken = bundles * pack
                balance[sku] -= taken
                row[1].append([sku, taken])
                row[2] -= bundles
                break
    return result
''',
    ),
    (
        'ful_reserved_stock',
        """ful_reserved_stock(stock, events, now) computes availability as of one minute.
Stock maps SKU strings to nonnegative integer on-hand counts. An event is
[reservation_id, revision, posted_minute, sku, units, expires_minute]. An ID is
a string, a revision is a positive integer unique for that ID, and all minutes
are nonnegative integers. Each event references a SKU in stock and specifies
nonnegative integer units. Events can be in any order; delayed delivery means
posting times need not follow revision order. Ignore events posted after now.
For each reservation ID use only its greatest remaining revision, which is a
complete replacement and may change its SKU. It holds units only if units are
positive and now is strictly before expires_minute. Zero units cancel the
reservation regardless of expiry. An expired or cancelled revision never
revives an older one. Sum active holds for each SKU. Return a dict with two
maps, 'available' (positive on-hand excess over holds, else zero) and
'shortfall' (positive holds excess over on-hand, else zero), each including
all stock SKUs. Do not modify the inputs.""",
        '''def ful_reserved_stock(stock, events, now):
    latest = {}
    for event in events:
        reservation, rev, posted, sku, units, expires = event
        if posted > now:
            continue
        old = latest.get(reservation)
        if old is None or rev > old[1]:
            latest[reservation] = event
    held = {sku: 0 for sku in stock}
    for reservation, rev, posted, sku, units, expires in latest.values():
        if now < expires:
            held[sku] += units
    return {'available': {sku: max(0, onhand - held[sku]) for sku, onhand in stock.items()},
            'shortfall': {sku: max(0, held[sku] - onhand) for sku, onhand in stock.items()}}
''',
        '''def ful_reserved_stock(stock, events, now):
    latest = {}
    for event in events:
        reservation, rev, posted, sku, units, expires = event
        if posted > now or units == 0 or expires <= now:
            continue
        old = latest.get(reservation)
        if old is None or rev > old[1]:
            latest[reservation] = event
    held = {sku: 0 for sku in stock}
    for reservation, rev, posted, sku, units, expires in latest.values():
        held[sku] += units
    return {'available': {sku: max(0, onhand - held[sku]) for sku, onhand in stock.items()},
            'shortfall': {sku: max(0, held[sku] - onhand) for sku, onhand in stock.items()}}
''',
        (
            ([{'A': 12, 'B': 4}, [['r', 1, 5, 'A', 6, 40], ['r', 2, 10, 'B', 2, 40], ['s', 1, 10, 'A', 4, 30]], 20],
             {'available': {'A': 8, 'B': 2}, 'shortfall': {'A': 0, 'B': 0}}),
            ([{'A': 8}, [['r', 2, 12, 'A', 0, 30], ['s', 1, 12, 'A', 1, 22], ['r', 1, 4, 'A', 5, 30]], 12],
             {'available': {'A': 7}, 'shortfall': {'A': 0}}),
            ([{'A': 5}, [['r', 1, 2, 'A', 1, 20], ['r', 2, 7, 'A', 4, 10], ['s', 1, 9, 'A', 8, 11]], 10],
             {'available': {'A': 0}, 'shortfall': {'A': 3}}),
            ([{'A': 3, 'B': 0}, [['r', 3, 15, 'A', 3, 30], ['r', 2, 11, 'A', 2, 20], ['s', 1, 12, 'B', 1, 13]], 12],
             {'available': {'A': 1, 'B': 0}, 'shortfall': {'A': 0, 'B': 1}}),
            ([{'A': 0}, [], 0], {'available': {'A': 0}, 'shortfall': {'A': 0}}),
        ),
        (
            ([{'A': 10, 'B': 6}, [['r', 2, 20, 'B', 3, 50], ['r', 1, 22, 'A', 6, 50], ['s', 1, 26, 'A', 2, 40]], 30],
             {'available': {'A': 8, 'B': 3}, 'shortfall': {'A': 0, 'B': 0}}),
            ([{'X': 4}, [['s', 2, 11, 'X', 8, 18], ['s', 3, 10, 'X', 0, 10], ['t', 1, 12, 'X', 3, 25]], 12],
             {'available': {'X': 1}, 'shortfall': {'X': 0}}),
            ([{'A': 5, 'B': 2}, [['r', 4, 2, 'A', 3, 8], ['r', 3, 7, 'A', 6, 20], ['r', 5, 9, 'B', 1, 20],
                                 ['s', 1, 4, 'B', 1, 10]], 8],
             {'available': {'A': 5, 'B': 1}, 'shortfall': {'A': 0, 'B': 0}}),
        ),
        '''def ful_reserved_stock(stock, events, now):
    latest = {}
    for event in events:
        reservation, rev, posted, sku, units, expires = event
        if posted > now:
            continue
        old = latest.get(reservation)
        if old is None or (posted, rev) > (old[2], old[1]):
            latest[reservation] = event
    held = {sku: 0 for sku in stock}
    for reservation, rev, posted, sku, units, expires in latest.values():
        if now < expires:
            held[sku] += units
    return {'available': {sku: max(0, onhand - held[sku]) for sku, onhand in stock.items()},
            'shortfall': {sku: max(0, held[sku] - onhand) for sku, onhand in stock.items()}}
''',
    ),
    (
        'ful_pack_cutoff',
        """ful_pack_cutoff(orders, shifts, runs) quotes the first carrier run each order can make.
All times are nonnegative integer minutes on one continuous clock. An order is
[ready_minute, packing_minutes] and is processed independently of other orders.
Shifts are [open_minute, close_minute] with open < close, in nondecreasing
opening order. If any shifts overlap, even with no orders, raise
ValueError('overlapping packing shifts'). Touching shifts are valid.
Packing may start no earlier than ready_minute and only uses minutes
inside shifts: [open, close) contributes close - open minutes, and finishing
exactly at close is allowed. During a gap, retain all packing progress and
resume at the next opening. An order with zero packing minutes is already
complete at ready_minute, even outside a shift. Runs are [cutoff_minute,
departure_minute] with cutoff <= departure, already in strictly increasing
departure order. Cutoffs need not be sorted. A completed order makes a run if
its completion time is at most that run's cutoff. Return one entry per order
in input order: its first feasible departure minute, or None if packing
cannot finish or no run qualifies. Do not modify the inputs.""",
        '''def ful_pack_cutoff(orders, shifts, runs):
    end = -1
    for opens, closes in shifts:
        if opens < end:
            raise ValueError('overlapping packing shifts')
        end = closes
    result = []
    for ready, work in orders:
        done = ready if not work else None
        if work:
            for opens, closes in shifts:
                start = max(ready, opens)
                if start >= closes:
                    continue
                if work <= closes - start:
                    done = start + work
                    break
                work -= closes - start
        departure = None
        if done is not None:
            for cutoff, leaves in runs:
                if done <= cutoff:
                    departure = leaves
                    break
        result.append(departure)
    return result
''',
        '''def ful_pack_cutoff(orders, shifts, runs):
    end = -1
    for opens, closes in shifts:
        if opens < end:
            raise ValueError('overlapping packing shifts')
        end = closes
    result = []
    for ready, work in orders:
        done = ready + work
        departure = None
        for cutoff, leaves in runs:
            if done <= cutoff:
                departure = leaves
                break
        result.append(departure)
    return result
''',
        (
            ([[[8, 5], [14, 4], [19, 0], [24, 4], [3, 9]], [[10, 20], [30, 40]], [[18, 22], [37, 44]]],
             [22, 22, 44, 44, 44]),
            ([[[4, 4], [8, 1], [12, 4], [14, 20]], [[4, 8], [12, 16]], [[8, 9], [15, 17], [16, 18]]],
             [9, 17, 18, None]),
            ([[[3, 0], [3, 1], [10, 0]], [], [[3, 5], [9, 11]]], [5, None, None]),
            ([[[5, 2], [6, 3], [12, 0], [13, 0]], [[0, 20]], [[8, 11], [6, 12], [12, 13]]],
             [11, 13, 13, None]),
            ([[], [[1, 5], [4, 8]], []], ValueError('overlapping packing shifts')),
        ),
        (
            ([[[15, 8], [15, 14], [19, 1]], [[10, 20], [30, 40]], [[33, 34], [39, 41], [42, 44]]],
             [34, 41, 34]),
            ([[[2, 4], [0, 8], [4, 2], [5, 4]], [[0, 3], [3, 6], [9, 11]], [[6, 7], [10, 12], [11, 13]]],
             [7, 13, 7, None]),
            ([[[4, 5], [5, 4], [6, 0]], [[2, 5], [10, 13], [20, 30]], [[21, 22], [23, 24], [25, 26]]],
             [22, 22, 22]),
        ),
        '''def ful_pack_cutoff(orders, shifts, runs):
    end = -1
    for opens, closes in shifts:
        if opens < end:
            raise ValueError('overlapping packing shifts')
        end = closes
    result = []
    for ready, work in orders:
        done = ready if not work else None
        if work:
            for opens, closes in shifts:
                start = max(ready, opens)
                if start + work <= closes:
                    done = start + work
                    break
        departure = None
        if done is not None:
            for cutoff, leaves in runs:
                if done <= cutoff:
                    departure = leaves
                    break
        result.append(departure)
    return result
''',
    ),
    (
        'ful_dispatch_manifest',
        """ful_dispatch_manifest(lines, weight_limit, pallet_limit, pallet_size) loads a single truck.
Each line is [order_id, zone, cartons, weight_per_carton]. IDs and zones are
strings, cartons are positive integers, and per-carton weights are positive
integers in one common unit. The limits are nonnegative integers; pallet_size
is a positive integer giving the maximum cartons on a pallet. All lines for
an order, possibly interleaved with other orders or repeating a zone, must go
together. Consider orders in first-appearance order. Load an order only if
adding all of its lines keeps both total weight and required pallets at or
below their limits. A pallet may be shared by orders but not by zones: the
required count for each zone is its total loaded cartons rounded up to whole
pallets; the truck's pallet count is the sum of those counts. A deferred order
consumes no capacity; continue to consider later orders. Return a dict with
'loaded' and 'deferred' lists of order IDs in consideration order, 'weight'
for the final loaded weight, and 'pallets' mapping only loaded zones to their
final pallet counts. Do not modify the inputs.""",
        '''def ful_dispatch_manifest(lines, weight_limit, pallet_limit, pallet_size):
    orders = {}
    for order, zone, cartons, each in lines:
        orders.setdefault(order, []).append([zone, cartons, each])
    counts = {}
    loaded = []
    deferred = []
    weight = 0
    for order, batch in orders.items():
        after = counts.copy()
        move_weight = 0
        for zone, cartons, each in batch:
            after[zone] = after.get(zone, 0) + cartons
            move_weight += cartons * each
        pallets = sum((n + pallet_size - 1) // pallet_size for n in after.values())
        if weight + move_weight > weight_limit or pallets > pallet_limit:
            deferred.append(order)
            continue
        weight += move_weight
        counts = after
        loaded.append(order)
    return {'loaded': loaded, 'deferred': deferred, 'weight': weight,
            'pallets': {zone: (n + pallet_size - 1) // pallet_size for zone, n in counts.items()}}
''',
        '''def ful_dispatch_manifest(lines, weight_limit, pallet_limit, pallet_size):
    orders = {}
    for order, zone, cartons, each in lines:
        orders.setdefault(order, []).append([zone, cartons, each])
    counts = {}
    loaded = []
    deferred = []
    weight = 0
    used_cartons = 0
    for order, batch in orders.items():
        move_weight = sum(cartons * each for zone, cartons, each in batch)
        move_cartons = sum(cartons for zone, cartons, each in batch)
        if weight + move_weight > weight_limit or used_cartons + move_cartons > pallet_limit * pallet_size:
            deferred.append(order)
            continue
        weight += move_weight
        used_cartons += move_cartons
        loaded.append(order)
        for zone, cartons, each in batch:
            counts[zone] = counts.get(zone, 0) + cartons
    return {'loaded': loaded, 'deferred': deferred, 'weight': weight,
            'pallets': {zone: (n + pallet_size - 1) // pallet_size for zone, n in counts.items()}}
''',
        (
            ([[['m1', 'N', 2, 3], ['m2', 'S', 2, 2], ['m3', 'N', 3, 1]], 14, 1, 4],
             {'loaded': ['m1'], 'deferred': ['m2', 'm3'], 'weight': 6, 'pallets': {'N': 1}}),
            ([[['m1', 'N', 2, 2], ['m2', 'S', 1, 1], ['m1', 'N', 2, 3], ['m3', 'W', 2, 2]], 7, 2, 4],
             {'loaded': ['m2', 'm3'], 'deferred': ['m1'], 'weight': 5, 'pallets': {'S': 1, 'W': 1}}),
            ([[['o1', 'N', 1, 1], ['o1', 'N', 3, 2], ['o2', 'N', 1, 2], ['o3', 'S', 4, 1]], 13, 3, 4],
             {'loaded': ['o1', 'o2', 'o3'], 'deferred': [], 'weight': 13, 'pallets': {'N': 2, 'S': 1}}),
            ([[['aa', 'N', 1, 2], ['aa', 'S', 2, 1], ['bb', 'S', 4, 1]], 6, 1, 4],
             {'loaded': ['bb'], 'deferred': ['aa'], 'weight': 4, 'pallets': {'S': 1}}),
            ([[['solo', 'S', 1, 1]], 10, 0, 2],
             {'loaded': [], 'deferred': ['solo'], 'weight': 0, 'pallets': {}}),
        ),
        (
            ([[['A', 'N', 2, 2], ['B', 'N', 2, 3], ['C', 'S', 1, 1]], 10, 1, 4],
             {'loaded': ['A', 'B'], 'deferred': ['C'], 'weight': 10, 'pallets': {'N': 1}}),
            ([[['A', 'F', 1, 1], ['B', 'F', 2, 2], ['A', 'Z', 1, 3], ['C', 'Z', 2, 1]], 10, 2, 4],
             {'loaded': ['A', 'B', 'C'], 'deferred': [], 'weight': 10, 'pallets': {'F': 1, 'Z': 1}}),
            ([[['A', 'N', 3, 1], ['B', 'N', 3, 1], ['C', 'N', 2, 1], ['D', 'S', 1, 1]], 9, 2, 4],
             {'loaded': ['A', 'B', 'C'], 'deferred': ['D'], 'weight': 8, 'pallets': {'N': 2}}),
        ),
        '''def ful_dispatch_manifest(lines, weight_limit, pallet_limit, pallet_size):
    orders = {}
    for order, zone, cartons, each in lines:
        orders.setdefault(order, []).append([zone, cartons, each])
    counts = {}
    loaded = []
    deferred = []
    weight = 0
    used_pallets = 0
    for order, batch in orders.items():
        group = {}
        move_weight = 0
        for zone, cartons, each in batch:
            group[zone] = group.get(zone, 0) + cartons
            move_weight += cartons * each
        move_pallets = sum((n + pallet_size - 1) // pallet_size for n in group.values())
        if weight + move_weight > weight_limit or used_pallets + move_pallets > pallet_limit:
            deferred.append(order)
            continue
        weight += move_weight
        used_pallets += move_pallets
        loaded.append(order)
        for zone, cartons in group.items():
            counts[zone] = counts.get(zone, 0) + cartons
    return {'loaded': loaded, 'deferred': deferred, 'weight': weight,
            'pallets': {zone: (n + pallet_size - 1) // pallet_size for zone, n in counts.items()}}
''',
    ),
    (
        'ful_pick_origin',
        """ful_pick_origin(order, depots) routes an order to one or two warehouses.
Order maps SKU strings to positive integer quantities. Each depot is
[depot_id, dispatch_fee, stock], with unique string IDs, nonnegative integer
fees, and stock maps from SKUs to nonnegative integer quantities. Missing stock
is zero. Return [] for an empty order. Always prefer a depot that can ship the
whole order, even if a split would be cheaper. Among single-depot plans choose
by ascending (dispatch_fee, depot_id). If none can ship alone, consider every
ordered pair of distinct depots. For each pair, the primary ships as many
units of each requested SKU as it can, up to demand, and the secondary must
be able to ship every remaining unit. Both depots must ship something. Rank
feasible pairs by ascending (sum of dispatch fees, total units assigned to
secondary, primary depot_id, secondary depot_id), using ordinary string order
for IDs. Return None if no whole-order plan exists. Otherwise return a list of
[depot_id, {sku: units_shipped}] rows, primary first, omitting zero quantities.
Do not modify the inputs.""",
        '''def ful_pick_origin(order, depots):
    if not order:
        return []
    for site, fee, stock in sorted(depots, key=lambda depot: (depot[1], depot[0])):
        if all(stock.get(sku, 0) >= qty for sku, qty in order.items()):
            return [[site, order.copy()]]
    best_rank = None
    best = None
    for site, fee, stock in depots:
        first = {}
        rest = {}
        for sku, qty in order.items():
            take = min(qty, stock.get(sku, 0))
            if take:
                first[sku] = take
            if take < qty:
                rest[sku] = qty - take
        if not first:
            continue
        remaining_units = sum(rest.values())
        for other, other_fee, available in depots:
            if other == site:
                continue
            rank = (fee + other_fee, remaining_units, site, other)
            if best_rank is not None and rank >= best_rank:
                continue
            if all(available.get(sku, 0) >= qty for sku, qty in rest.items()):
                best_rank = rank
                best = [[site, first], [other, rest]]
    return best
''',
        '''def ful_pick_origin(order, depots):
    if not order:
        return []
    ranked = sorted(depots, key=lambda depot: (depot[1], depot[0]))
    for site, fee, stock in ranked:
        if all(stock.get(sku, 0) >= qty for sku, qty in order.items()):
            return [[site, order.copy()]]
    for site, fee, stock in ranked:
        first = {}
        rest = {}
        for sku, qty in order.items():
            take = min(qty, stock.get(sku, 0))
            if take:
                first[sku] = take
            if take < qty:
                rest[sku] = qty - take
        if not first:
            continue
        for other, other_fee, available in ranked:
            if other != site and all(available.get(sku, 0) >= qty for sku, qty in rest.items()):
                return [[site, first], [other, rest]]
        return None
    return None
''',
        (
            ([{'X': 2, 'Y': 1}, [['B', 7, {'X': 2, 'Y': 2}], ['A', 7, {'X': 3, 'Y': 1}],
                                 ['C', 1, {'X': 2}], ['D', 1, {'Y': 1}]]], [['A', {'X': 2, 'Y': 1}]]),
            ([{'X': 3, 'Y': 3, 'Z': 1}, [['cheap', 1, {'X': 1}], ['south', 4, {'Y': 2}],
                                         ['north', 3, {'X': 3, 'Y': 1, 'Z': 1}]]],
             [['north', {'X': 3, 'Y': 1, 'Z': 1}], ['south', {'Y': 2}]]),
            ([{'A': 3, 'B': 2}, [['dock-c', 5, {'A': 3, 'B': 1}], ['dock-b', 3, {'B': 2}], ['dock-a', 2, {'A': 3}]]],
             [['dock-a', {'A': 3}], ['dock-b', {'B': 2}]]),
            ([{'A': 1, 'B': 1, 'C': 1}, [['east', 0, {'A': 1}], ['west', 1, {'B': 1}], ['north', 2, {'C': 1}]]], None),
            ([{}, [['central', 5, {'A': 50}]]], []),
        ),
        (
            ([{'A': 3, 'B': 3}, [['a', 1, {'A': 2}], ['z', 1, {'A': 1, 'B': 3}]]],
             [['z', {'A': 1, 'B': 3}], ['a', {'A': 2}]]),
            ([{'A': 4, 'B': 2}, [['a', 2, {'A': 2}], ['b', 2, {'A': 2, 'B': 2}], ['z', 2, {'A': 4, 'B': 1}]]],
             [['z', {'A': 4, 'B': 1}], ['b', {'B': 1}]]),
            ([{'A': 5, 'B': 4}, [['a', 0, {'A': 2}], ['z', 3, {'A': 5, 'B': 3}], ['b', 3, {'A': 3, 'B': 4}]]],
             [['b', {'A': 3, 'B': 4}], ['a', {'A': 2}]]),
        ),
        '''def ful_pick_origin(order, depots):
    if not order:
        return []
    for site, fee, stock in sorted(depots, key=lambda depot: (depot[1], depot[0])):
        if all(stock.get(sku, 0) >= qty for sku, qty in order.items()):
            return [[site, order.copy()]]
    best_rank = None
    best = None
    for site, fee, stock in depots:
        first = {}
        rest = {}
        for sku, qty in order.items():
            take = min(qty, stock.get(sku, 0))
            if take:
                first[sku] = take
            if take < qty:
                rest[sku] = qty - take
        if not first:
            continue
        remaining_units = sum(rest.values())
        for other, other_fee, available in depots:
            if other == site:
                continue
            rank = (fee + other_fee, site, other, remaining_units)
            if best_rank is not None and rank >= best_rank:
                continue
            if all(available.get(sku, 0) >= qty for sku, qty in rest.items()):
                best_rank = rank
                best = [[site, first], [other, rest]]
    return best
''',
    ),
)
