"""Deterministic three-window recall fixture for the 256K agent panel."""
import hashlib
import random
import re


_LETTERS = 260800
_WINDOWS = ((13040, 'AMBER WINDOW'), (130400, 'COBALT WINDOW'), (247760, 'JADE WINDOW'))
_LOWERCASE = bytes((b'abcdefghijklmnopqrstuvwxyz' * 10)[:256])


def _filler(rng, length):
    # Each letter has its own leading space, including the first after a marker.
    data = bytearray(b' ') * (2 * length)
    data[1::2] = rng.randbytes(length).translate(_LOWERCASE)
    return data.decode('ascii')


def archive(tag: str) -> tuple[str, str]:
    """Return the matched request text and its exact, in-memory answer."""
    if not isinstance(tag, str) or re.fullmatch('[0-9a-f]{16}', tag) is None:
        raise ValueError('invalid archive tag')

    rng = random.Random(int(tag, 16))
    lines = ['Archive retrieval task. Each named WINDOW marker line gives one eight-character '
             'lowercase hexadecimal code. The space-separated letters are filler.']
    keys = []
    used = set()
    start = 0
    for end, marker in _WINDOWS:
        value = int.from_bytes(hashlib.blake2s(f'{tag}:{marker}'.encode('ascii'), digest_size=4).digest(), 'big')
        while value in used:  # At most two earlier windows can collide.
            value = (value + 1) & 0xFFFFFFFF
        used.add(value)
        key = f'{value:08x}'
        keys.append(key)
        lines.extend((_filler(rng, end - start), f'[{marker}] code: {key}'))
        start = end
    lines.extend((_filler(rng, _LETTERS - start),
                  'End of archive. Return only the three exact codes from the marker lines, '
                  'in this order: AMBER WINDOW, COBALT WINDOW, JADE WINDOW. '
                  'Separate the codes with single spaces. Do not include labels, punctuation, or explanation.'))
    return '\n'.join(lines), ' '.join(keys)
