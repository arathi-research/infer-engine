"""Offline STAP comparison for the fixed, two-token Qwen4 MTP diagnostic."""
from collections.abc import Sequence
from hashlib import sha256
from math import isfinite
from os import SEEK_CUR, SEEK_END
import re
from struct import Struct, iter_unpack
from sys import byteorder

from deep256_panel import Invalid, need

_POSITIONS = 29  # 28 prompt inputs and the first forced output as the next input
_LAYERS = 39
_WIDTH = 2048
_VOCAB = 248320
_HEADER = Struct(f'<4siii{_LAYERS}i')
_ROW = Struct('<ii')
_CELL_BYTES = _WIDTH * 4
_PAYLOAD_BYTES = _LAYERS * _CELL_BYTES
_ROW_BYTES = _ROW.size + _PAYLOAD_BYTES
_SHA256 = re.compile('[0-9a-f]{64}')
_ARMS = ('A1', 'B1', 'B2', 'A2')
_PAIRS = (('A1', 'A2'), ('B1', 'B2'), ('A1', 'B1'), ('A1', 'B2'), ('A2', 'B1'), ('A2', 'B2'))


def _read(stream, size):
    data = stream.read(size)
    need(isinstance(data, bytes) and len(data) == size, 'incomplete or nonbinary tap capture')
    return data


def _token(token):
    return type(token) is int and 0 <= token < _VOCAB


def read_taps(stream, *, offset, inputs, extra):
    """Return {'sha256': [position][layer]} hashes of exact valid FP32 bytes.

    Call after release. A nonzero ready offset must mark a record boundary;
    preceding rows and speculative payloads are not comparison material.
    """
    need(type(offset) is int and (offset == 0 or
         offset >= _HEADER.size and (offset - _HEADER.size) % _ROW_BYTES == 0), 'invalid ready tap offset')
    need(isinstance(inputs, Sequence) and len(inputs) == _POSITIONS and all(map(_token, inputs)),
         'invalid expected tap inputs')
    need(type(extra) is int and 0 <= extra <= 3, 'invalid speculative tap count')
    start = offset or _HEADER.size
    try:
        need(stream.seek(0, SEEK_END) == start + (_POSITIONS + extra) * _ROW_BYTES,
             'wrong tap capture length')
        stream.seek(0)
        magic, version, width, count, *layers = _HEADER.unpack(_read(stream, _HEADER.size))
        need((magic, version, width, count) == (b'STAP', 1, _WIDTH, _LAYERS)
             and sorted(layers) == list(range(_LAYERS)), 'wrong tap header')
        stream.seek(start)
        hashes = []
        for position in range(_POSITIONS + extra):
            at, token = _ROW.unpack(_read(stream, _ROW.size))
            need(at == position and _token(token), 'invalid tap row position or input')
            if position >= _POSITIONS:
                stream.seek(_PAYLOAD_BYTES, SEEK_CUR)
                continue
            need(token == inputs[position], 'tap input mismatch')
            row = [''] * _LAYERS
            for layer in layers:
                data = _read(stream, _CELL_BYTES)
                values = (memoryview(data).cast('f') if byteorder == 'little'
                          else (value for value, in iter_unpack('<f', data)))
                need(all(map(isfinite, values)), 'nonfinite valid tap cell')
                row[layer] = sha256(data).hexdigest()
            hashes.append(row)
    except (OSError, ValueError):
        raise Invalid('unreadable tap capture') from None
    return {'sha256': hashes}


def _hashes(result):
    need(isinstance(result, dict) and result.keys() == {'sha256'}, 'invalid tap receipt')
    rows = result['sha256']
    need(isinstance(rows, list) and len(rows) == _POSITIONS, 'invalid tap receipt positions')
    for row in rows:
        need(isinstance(row, list) and len(row) == _LAYERS and all(
            isinstance(h, str) and _SHA256.fullmatch(h) for h in row), 'invalid tap receipt cells')
    return rows


def _changes(cells):
    count = 0
    first_position = first_layer = None
    for p, layer in cells:
        if count == 0:
            first_position = first_layer = [p, layer]
        elif (layer, p) < (first_layer[1], first_layer[0]):
            first_layer = [p, layer]
        count += 1
    return dict(changed_cells=count, by_position=first_position, by_layer=first_layer)


def _frontier(repeatable, unstable, reverse=False):
    if repeatable is not None and (unstable is None or
            (repeatable[::-1] < unstable[::-1] if reverse else repeatable < unstable)):
        return repeatable
    return None


def compare_taps(arms):
    """Compare all six pairs; coordinates are [position, layer] in either order.

    Within-arm drift makes the bracket unstable. In each traversal, only a
    repeatable cross-arm difference strictly before any drift is a frontier.
    """
    need(isinstance(arms, dict) and arms.keys() == set(_ARMS), 'wrong tap comparison arms')
    hashes = {arm: _hashes(arms[arm]) for arm in _ARMS}
    contrasts = {}
    for left, right in _PAIRS:
        a, b = hashes[left], hashes[right]
        contrasts[f'{left}-{right}'] = _changes((p, layer) for p in range(_POSITIONS)
                                                for layer in range(_LAYERS) if a[p][layer] != b[p][layer])
    a1, b1, b2, a2 = (hashes[arm] for arm in _ARMS)
    unstable = _changes((p, layer) for p in range(_POSITIONS) for layer in range(_LAYERS)
                        if a1[p][layer] != a2[p][layer] or b1[p][layer] != b2[p][layer])
    repeatable = _changes((p, layer) for p in range(_POSITIONS) for layer in range(_LAYERS)
                          if a1[p][layer] == a2[p][layer] and b1[p][layer] == b2[p][layer]
                          and a1[p][layer] != b1[p][layer])
    drift, changed = unstable['changed_cells'], repeatable['changed_cells']
    return dict(cells=_POSITIONS * _LAYERS, distinct_cells=drift + changed, unstable_cells=drift,
                repeatable_changed_cells=changed, contrasts=contrasts,
                status='unstable' if drift else 'stable_difference' if changed else 'identical',
                first_unstable=dict(by_position=unstable['by_position'], by_layer=unstable['by_layer']),
                first_repeatable=dict(by_position=_frontier(repeatable['by_position'], unstable['by_position']),
                                      by_layer=_frontier(repeatable['by_layer'], unstable['by_layer'], reverse=True)))
