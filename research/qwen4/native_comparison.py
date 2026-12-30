"""Offline native diagnostics. The owner must authenticate the plan and seals separately."""
from hashlib import sha256
from itertools import combinations
import struct

import native_boundary as boundary
import native_coding as coding
import native_inputs as inputs
import native_worker as worker


_ROW = struct.Struct('<IIII32s')
_LIMITS = {'output': worker.MAX_OUTPUT, 'trace': 32 << 20, 'head': 76 + 8192 * _ROW.size}
_PRIORITY = ('inputs', 'routes', 'head', 'picks')


def _seals(plan, trusted, bundles, *, prefix=False):
    if (type(trusted) is not dict or trusted.keys() != {'plan', 'arms'} or
            type(trusted['plan']) is not str or type(plan) is not dict or
            type(trusted['arms']) is not dict or type(bundles) is not dict):
        raise ValueError('invalid diagnostic inventory or order')
    arms = tuple(bundles)
    if (not arms or arms != inputs.ORDER[:len(arms)] or tuple(trusted['arms']) != arms or
            (not prefix and arms != inputs.ORDER)):
        raise ValueError('invalid diagnostic inventory or order')
    try:
        digest = boundary.digest(plan)
    except (TypeError, ValueError, RecursionError):
        raise ValueError('invalid diagnostic plan') from None
    if trusted['plan'] != digest:
        raise ValueError('unsealed diagnostic plan')
    seen = set()
    for arm in arms:
        seals, files = trusted['arms'][arm], bundles[arm]
        if any(type(obj) is not dict or obj.keys() != _LIMITS.keys() for obj in (seals, files)):
            raise ValueError('invalid arm inventory')
        for name, limit in _LIMITS.items():
            data, seal = files[name], seals[name]
            if (type(data) is not bytes or not 0 < len(data) <= limit or
                    type(seal) is not str or seal != sha256(data).hexdigest()):
                raise ValueError('invalid or unsealed diagnostic artifact')
            # Equal outputs are expected. The two witnesses must be arm-specific.
            if name != 'output':
                if seal in seen:
                    raise ValueError('reused diagnostic witness')
                seen.add(seal)


def _heads(data, spec, histories):
    count = sum(windows[-1]['position'] + windows[-1]['width'] for windows in histories)
    if (not 1 <= count <= 8192 or len(data) != 76 + count * _ROW.size or
            not data.startswith(b'NHD1' + boundary.binding_id(spec).encode('ascii')) or
            data[-8:] != struct.pack('<4sI', b'NEND', count)):
        raise ValueError('invalid head binding, framing or count')
    offset = 68
    result = []
    for generation, windows in enumerate(histories, 1):
        hashes = []
        for window in windows:
            for position, pick in enumerate(window['picks'], window['position']):
                g, p, token, kind, digest = _ROW.unpack_from(data, offset)
                if (g, p, token, kind) != (generation, position, pick, 14):
                    raise ValueError('head row disagrees with committed window or Q6_K type')
                hashes.append(digest)
                offset += _ROW.size
        result.append(hashes)
    return result


def _read(spec, files):
    data = files['output']
    if b'\r' in data or b'\0' in data or data.startswith(b'\xef\xbb\xbf') or b'\n\xef\xbb\xbf' in data:
        raise ValueError('invalid native JSONL framing')
    try:
        rows = worker._rows(data, len(spec['requests']))
    except (ValueError, RecursionError):
        raise ValueError('invalid native JSONL') from None
    histories = boundary.validate_trace(spec, files['trace'], rows)
    return rows, histories, _heads(files['head'], spec, histories)


def _window(left, right, a, b):
    # Within one prompt window the inputs are fixed; decode windows have width 1.
    # Do not inspect a head after a v1 divergence, or at a changed input/route.
    change = boundary.compare_equal_history([[left]], [[right]])
    end = left['position'] + left['width']
    if change:
        end = change['position'] + (change['field'] == 'picks')
    for pos in range(left['position'], end):
        if a[pos] != b[pos]:
            return pos, 'head'
    if change:
        return change['position'], change['field']
    return None


def _difference(histories, heads):
    arms = tuple(histories)
    for request, windows in enumerate(histories['A1']):
        pairs = [(left, request, right) for left, right in combinations(arms, 2)]
        if request in (2, 3):
            pairs.extend((arm, 0, arm) for arm in arms)
        # The cap-1 request ends at the final prompt pick. For equal caps, any
        # shorter history must already have differed at its terminating pick.
        for index in range(len(windows)):
            first = None
            for left, control, right in pairs:
                change = _window(histories[left][control][index], histories[right][request][index],
                                 heads[left][control], heads[right][request])
                if change:
                    position, field = change
                    key = position, _PRIORITY.index(field)
                    if first is None or key < first[0]:
                        first = key, dict(left=left, right=right, control_request=control,
                                          request=request, position=position, field=field)
            if first:
                return first[1]
    return None


def _check(plan, trusted, bundles, profile, reference, *, prefix):
    _seals(plan, trusted, bundles, prefix=prefix)
    inputs.check_plan(plan, profile, reference)
    rows, histories, heads = {}, {}, {}
    for arm in bundles:
        rows[arm], histories[arm], heads[arm] = _read(plan['specs'][arm], bundles[arm])
    difference = _difference(histories, heads)
    if difference:
        # A valid changed stop or answer is diagnostic evidence, not a failed
        # control. Detached text is malformed even when a prediction changed.
        for batch in rows.values():
            inputs.check_controls(plan, batch, reference, through=difference['request'])
            if any(reference.decode(row['ids']) != row['text'] for row in batch[difference['request']:]):
                raise ValueError('detached output text')
        return dict(outcome='mismatch', difference=difference, coding=None, timing=False, deployment=False)

    for batch in rows.values():
        inputs.check_controls(plan, batch, reference)
    return rows


def check_prefix(plan, trusted, bundles, *, profile, reference):
    """Validate a nonempty ordered arm prefix without grading."""
    result = _check(plan, trusted, bundles, profile, reference, prefix=True)
    return result if 'outcome' in result else None


def compare(plan, trusted, bundles, *, profile, reference):
    """Check preauthenticated owner seals, then compare and grade a complete batch.

    Supplied hashes cannot establish ownership, execution, or permission to run.
    Request and absolute input positions in a difference are zero-based.
    """
    rows = _check(plan, trusted, bundles, profile, reference, prefix=False)
    if 'outcome' in rows:
        return rows
    # All four complete, independently bound histories match. Grade B1 once.
    batch = rows['B1']
    grade = coding.grade(*coding.CASE, plan['requests'][4], batch[4], reference=reference,
                         spec=plan['specs']['B1'], trace=bundles['B1']['trace'], rows=batch, index=4)
    verdict = {name: grade[name] for name in ('primary', 'holdout', 'verified', 'checks')}
    return dict(outcome='equal' if verdict['verified'] else 'coding_failure', difference=None,
                coding=verdict, timing=False, deployment=False)
