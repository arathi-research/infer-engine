"""Pure, fixed-shape STRP residency ranking and held-out screening.

Route summaries map global pair IDs to (distinct group dispatches, token rows).
Windows are externally derived physical CPU-active window counts, not estimates.
"""

import struct

LAYERS = 40
EXPERTS = 256
PAIRS = LAYERS * EXPERTS
SLOTS = 9400
_HEADER = struct.Struct('<4s5I')
_SIZE = _HEADER.size + PAIRS * 8


def _order(order):
    if not isinstance(order, (list, tuple)) or len(order) != PAIRS:
        raise ValueError('ranking must contain every pair')
    if any(type(x) is not int or not 0 <= x < PAIRS for x in order):
        raise ValueError('invalid pair ID')
    if len(set(order)) != PAIRS:
        raise ValueError('ranking is not a permutation')
    return order if isinstance(order, list) else list(order)


def read_profile(raw: bytes):
    """Decode the complete version-1 40x256 native profile, including its inverse."""
    if type(raw) is not bytes or len(raw) != _SIZE:
        raise ValueError('invalid profile length or type')
    if _HEADER.unpack_from(raw) != (b'STRP', 1, LAYERS, EXPERTS, PAIRS, PAIRS):
        raise ValueError('invalid profile header')
    pairs = struct.iter_unpack('<HH', memoryview(raw)[_HEADER.size:_HEADER.size + PAIRS * 4])
    order = []
    for layer, expert in pairs:
        if layer >= LAYERS or expert >= EXPERTS:
            raise ValueError('invalid profile pair')
        order.append(layer * EXPERTS + expert)
    _order(order)
    table = struct.unpack_from(f'<{PAIRS}i', raw, _HEADER.size + PAIRS * 4)
    if any(table[pair] != rank for rank, pair in enumerate(order)):
        raise ValueError('invalid inverse rank table')
    return order


def encode_profile(order):
    """Encode a full permutation exactly as native write_expert_profile does."""
    order = _order(order)
    result = bytearray(_SIZE)
    _HEADER.pack_into(result, 0, b'STRP', 1, LAYERS, EXPERTS, PAIRS, PAIRS)
    table_offset = _HEADER.size + PAIRS * 4
    for rank, pair in enumerate(order):
        struct.pack_into('<HH', result, _HEADER.size + rank * 4, *divmod(pair, EXPERTS))
        struct.pack_into('<i', result, table_offset + pair * 4, rank)
    return bytes(result)


def _summaries(rows, count, label):
    if type(rows) is not list or len(rows) != count:
        raise ValueError(f'{label} must contain {count} summaries')
    for row in rows:
        if type(row) is not dict:
            raise ValueError(f'invalid {label} summary')
        for pair, counts in row.items():
            if type(pair) is not int or not 0 <= pair < PAIRS:
                raise ValueError('invalid summary pair')
            if (not isinstance(counts, (tuple, list)) or len(counts) != 2
                    or any(type(n) is not int for n in counts)):
                raise ValueError('invalid counts')
            dispatches, entries = counts
            if dispatches <= 0 or not dispatches <= entries <= 6 * dispatches:
                raise ValueError('inconsistent counts')


def learn(order, training):
    """Promote up to two cold experts per layer using only the 16 writers."""
    order = _order(order)
    _summaries(training, 16, 'training')
    frequency = [0] * PAIRS
    for row in training:
        for pair, (dispatches, _) in row.items():
            frequency[pair] += dispatches
    resident = [[] for _ in range(LAYERS)]
    cold = [[] for _ in range(LAYERS)]
    for rank, pair in enumerate(order):
        (resident if rank < SLOTS else cold)[pair // EXPERTS].append((rank, pair))
    result = order.copy()
    for layer in range(LAYERS):
        entrants = sorted(cold[layer], key=lambda x: (-frequency[x[1]], x[0]))
        exits = sorted(resident[layer], key=lambda x: (frequency[x[1]], -x[0]))
        for (in_rank, incoming), (out_rank, outgoing) in zip(entrants[:2], exits[:2]):
            if frequency[incoming] < 2 or frequency[incoming] <= frequency[outgoing]:
                break
            result[in_rank], result[out_rank] = outgoing, incoming
    return result


def _metrics(row, residents, windows):
    missed = [counts for pair, counts in row.items() if pair not in residents]
    return {'distinct_misses': sum(c[0] for c in missed),
            'weighted_misses': sum(c[1] for c in missed),
            'cpu_active_windows': windows}


def _total(rows, policy):
    keys = ('distinct_misses', 'weighted_misses', 'cpu_active_windows')
    return {key: sum(row[policy][key] for row in rows) for key in keys}


def evaluate(order, candidate, training, transfer, warm, windows):
    """Score the regenerated candidate; return only aggregate and case metrics.

    Case metrics follow the input order. A passing screen is a prerequisite for
    a later experiment, not evidence of live performance.
    """
    order = _order(order)
    candidate = _order(candidate)
    _summaries(training, 16, 'training')
    _summaries(transfer, 6, 'transfer')
    _summaries(warm, 2, 'warm')
    if candidate != learn(order, training):
        raise ValueError('candidate does not match training-derived ranking')
    if type(windows) is not list or len(windows) != 24:
        raise ValueError('windows must contain 24 pairs')
    control_resident, candidate_resident = set(order[:SLOTS]), set(candidate[:SLOTS])
    cases = []
    for row, pair in zip(training + transfer + warm, windows):
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or any(type(n) is not int or n < 0 for n in pair)):
            raise ValueError('invalid window pair')
        control = _metrics(row, control_resident, pair[0])
        trial = _metrics(row, candidate_resident, pair[1])
        for metric in (control, trial):
            misses, active = metric['distinct_misses'], metric['cpu_active_windows']
            if active > misses or (active == 0) != (misses == 0):
                raise ValueError('windows inconsistent with misses')
        cases.append({'control': control, 'candidate': trial})
    writers, heldout, warm_cases = cases[:16], cases[16:22], cases[22:]
    held_control, held_trial = _total(heldout, 'control'), _total(heldout, 'candidate')
    changes = len(control_resident - candidate_resident)
    warm_changed = [sum(1 for pair in row if (pair in control_resident) !=
                        (pair in candidate_resident)) for row in warm]
    for row, count in zip(warm_cases, warm_changed):
        row['residency_changes'] = count
    reasons = []
    if not changes:
        reasons.append('no_changes')
    if not held_control['distinct_misses'] or 100 * held_trial['distinct_misses'] > 95 * held_control['distinct_misses']:
        reasons.append('heldout_distinct_gain_below_5_percent')
    if any(r['candidate']['distinct_misses'] > r['control']['distinct_misses'] for r in heldout):
        reasons.append('transfer_distinct_regression')
    if sum(r['candidate']['distinct_misses'] < r['control']['distinct_misses'] for r in heldout) < 4:
        reasons.append('fewer_than_four_transfer_improvements')
    if held_trial['weighted_misses'] > held_control['weighted_misses']:
        reasons.append('transfer_weighted_regression')
    if held_trial['cpu_active_windows'] > held_control['cpu_active_windows']:
        reasons.append('transfer_window_regression')
    if any(warm_changed):
        reasons.append('warm_residency_changed')
    return {'screen': not reasons, 'reasons': reasons, 'changes': changes,
            'training': {'control': _total(writers, 'control'), 'candidate': _total(writers, 'candidate'), 'writers': writers},
            'transfer': {'control': held_control, 'candidate': held_trial, 'writers': heldout},
            'warm': {'control': _total(warm_cases, 'control'), 'candidate': _total(warm_cases, 'candidate'), 'cases': warm_cases}}
