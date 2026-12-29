"""Portable fixed-verifier wire reduction; receipts contain hashes, never token IDs.

Receipt v1: windows bind i/p/t/k and input_sha256 to the supplied shape.
Each row holds input_sha256, pick_sha256, logits_sha256 and 39 layer_sha256
fingerprints in layer order. Window matched counts committed teacher matches;
would_accept counts consecutive matching draft proposals before forcing. Top-level
matched and would_accept are their sums. compare reports changed field counts and
the first changed window, row, absolute position and optional layer.
Receipt v2 omits layer_sha256 entirely. It is valid only for the tap-free
step timer and must never satisfy a full intermediate-state comparison.
"""
from hashlib import sha256
from math import isfinite
from os import SEEK_END
import re
from struct import Struct, iter_unpack
from sys import byteorder

from deep256_campaign_guard import digest
from deep256_panel import Invalid, need

VOCAB = 248320
WIDTH = 2048
LAYERS = 39
_HEADER = Struct('<4sIII')
_WINDOW = Struct('<IIII')
_PAIR = Struct('<ii')
_FOOTER = Struct('<4sII')
_TAP_HEADER = Struct('<4siii39i')
_CELL = WIDTH * 4
_TAP_ROW = 8 + LAYERS * _CELL
_LOGITS = VOCAB * 4
_HASH = re.compile(r'[0-9a-f]{64}\Z')


def _token(x):
    return type(x) is int and 0 <= x < VOCAB


def schedule(prompt, continuation):
    """Return the exact decode schedule, including rejected and padded inputs."""
    need(type(prompt) is list and len(prompt) == 193 and all(map(_token, prompt)), 'invalid prompt')
    need(type(continuation) is list and 12 <= len(continuation) <= 256 and
         all(map(_token, continuation)) and continuation[-1] == 248046 and
         all(x not in (248044, 248046) for x in continuation[:-1]), 'invalid continuation')
    result = [dict(i=0, p=192, t=1, k=1, inputs=[prompt[-1]])]
    q = 1
    while q < len(continuation):
        i = len(result)
        inputs = [continuation[q-1]]
        for j in range(5):
            value = continuation[q+j] if q+j < len(continuation) else continuation[0]
            if i % 2 == 0 and j == 2 and q+j < len(continuation):
                value = (value + 1) % VOCAB
            inputs.append(value)
        k = min(len(continuation)-q, 6 if i % 2 else 3)
        result.append(dict(i=i, p=192+q, t=6, k=k, inputs=inputs))
        q += k
    return result


def _read(stream, n):
    data = stream.read(n)
    need(type(data) is bytes and len(data) == n, 'truncated binary capture')
    return data


def _fingerprint(data):
    values = (memoryview(data).cast('f') if byteorder == 'little' else
              (x for x, in iter_unpack('<f', data)))
    need(all(map(isfinite, values)), 'nonfinite capture')
    return sha256(data).hexdigest()


def _tap_header(taps, payload, prompt, count):
    need(type(payload) is int and (payload == 0 or payload >= _TAP_HEADER.size and
         (payload-_TAP_HEADER.size) % _TAP_ROW == 0), 'invalid ready offset')
    start = payload or _TAP_HEADER.size
    end = taps.seek(0, SEEK_END)
    extra_bytes = end-start-count*_TAP_ROW
    need(extra_bytes >= 0 and extra_bytes % _TAP_ROW == 0 and extra_bytes // _TAP_ROW <= 192, 'wrong tap extent')
    prefix = extra_bytes // _TAP_ROW
    taps.seek(0)
    magic, version, width, nlayer, *layers = _TAP_HEADER.unpack(_read(taps, _TAP_HEADER.size))
    need((magic, version, width, nlayer) == (b'STAP', 1, WIDTH, LAYERS) and
         sorted(layers) == list(range(LAYERS)), 'wrong tap header')
    taps.seek(start)
    # A partial prefill is a contiguous suffix immediately before decode position 192.
    for pos in range(192-prefix, 192):
        at, token = _PAIR.unpack(_read(taps, 8))
        need((at, token) == (pos, prompt[pos]), 'wrong prefill row')
        for _ in layers:
            _fingerprint(_read(taps, _CELL))
    return layers


def reduce_rows(rows, taps, payload, prompt, continuation):
    """Read every unforced output. Only a deliberate (None, None) omits taps."""
    plan = schedule(prompt, continuation)
    need((taps is None) == (payload is None), 'missing layer capture or offset')
    count = sum(w['t'] for w in plan)
    expected_rows_size = _HEADER.size + len(plan)*_WINDOW.size + count*(_PAIR.size+_LOGITS) + _FOOTER.size
    try:
        need(rows.seek(0, SEEK_END) == expected_rows_size, 'wrong rows extent')
        rows.seek(0)
        need(_HEADER.unpack(_read(rows, _HEADER.size)) == (b'FVR1', 193, len(continuation), VOCAB), 'wrong rows header')
        layers = _tap_header(taps, payload, prompt, count) if taps is not None else None
        output = []
        q = 0
        for w in plan:
            need(_WINDOW.unpack(_read(rows, _WINDOW.size)) == (w['i'], w['p'], w['t'], w['k']), 'wrong window')
            entries, picks = [], []
            for slot, expected in enumerate(w['inputs']):
                token, pick = _PAIR.unpack(_read(rows, _PAIR.size))
                need(token == expected and _token(pick), 'wrong row input or pick')
                logits = _fingerprint(_read(rows, _LOGITS))
                entry = dict(input_sha256=digest(token), pick_sha256=digest(pick), logits_sha256=logits)
                if layers is not None:
                    at, tap_token = _PAIR.unpack(_read(taps, 8))
                    need((at, tap_token) == (w['p']+slot, expected), 'wrong tap row')
                    layer_hashes = [''] * LAYERS
                    for layer in layers:
                        layer_hashes[layer] = _fingerprint(_read(taps, _CELL))
                    entry['layer_sha256'] = layer_hashes
                entries.append(entry)
                picks.append(pick)
            matched = sum(picks[j] == continuation[q+j] for j in range(w['k']))
            boundary = 0
            while boundary < w['t']-1 and picks[boundary] == w['inputs'][boundary+1]:
                boundary += 1
            output.append(dict(i=w['i'], p=w['p'], t=w['t'], k=w['k'],
                               input_sha256=digest(w['inputs']), rows=entries,
                               matched=matched, would_accept=boundary))
            q += w['k']
        need(_FOOTER.unpack(_read(rows, _FOOTER.size)) == (b'DONE', len(plan), q), 'wrong footer')
        need(not rows.read(1) and (taps is None or not taps.read(1)), 'trailing capture')
    except (OSError, ValueError, OverflowError):
        raise Invalid('unreadable capture') from None
    result = dict(version=1 if taps is not None else 2, windows=output, matched=sum(w['matched'] for w in output),
                  would_accept=sum(w['would_accept'] for w in output))
    validate(result, [dict(i=w['i'], p=w['p'], t=w['t'], k=w['k'],
                           input_sha256=digest(w['inputs'])) for w in plan], tapped=taps is not None)
    return result


def _hash(x):
    return type(x) is str and _HASH.fullmatch(x) is not None


def validate(receipt, shape, *, tapped=True):
    """Validate complete reduced evidence against an independently supplied shape."""
    fields = {'input_sha256', 'pick_sha256', 'logits_sha256'}
    if tapped:
        fields.add('layer_sha256')
    need(type(receipt) is dict and set(receipt) == {'version', 'windows', 'matched', 'would_accept'} and
         type(receipt['version']) is int and receipt['version'] == (1 if tapped else 2), 'invalid receipt')
    need(type(shape) is list and 2 <= len(shape) <= 256 and type(receipt['windows']) is list and
         len(receipt['windows']) == len(shape), 'invalid shape')
    q = 0
    matched = accepted = 0
    for i, (w, s) in enumerate(zip(receipt['windows'], shape)):
        need(type(s) is dict and set(s) == {'i', 'p', 't', 'k', 'input_sha256'} and
             all(type(s[x]) is int for x in ('i', 'p', 't', 'k')) and _hash(s['input_sha256']), 'invalid shape entry')
        need(s['i'] == i and s['p'] == 192+q and s['t'] == (1 if i == 0 else 6) and
             1 <= s['k'] <= (1 if i == 0 else (6 if i % 2 else 3)) and
             (i == len(shape)-1 or s['k'] == (1 if i == 0 else (6 if i % 2 else 3))), 'invalid schedule shape')
        need(type(w) is dict and set(w) == set(s) | {'rows', 'matched', 'would_accept'} and
             all(w[key] == value and type(w[key]) is type(value) for key, value in s.items()), 'shape mismatch')
        need(type(w['rows']) is list and len(w['rows']) == s['t'], 'invalid rows')
        for row in w['rows']:
            need(type(row) is dict and row.keys() == fields and
                 all(_hash(row[x]) for x in ('input_sha256', 'pick_sha256', 'logits_sha256')), 'invalid row')
            if tapped:
                need(type(row['layer_sha256']) is list and len(row['layer_sha256']) == LAYERS and
                     all(map(_hash, row['layer_sha256'])), 'invalid layer fingerprints')
        need(type(w['matched']) is int and 0 <= w['matched'] <= s['k'] and
             type(w['would_accept']) is int and 0 <= w['would_accept'] < s['t'], 'invalid window counts')
        q += s['k']
        matched += w['matched']
        accepted += w['would_accept']
    need(12 <= q <= 256 and type(receipt['matched']) is int and receipt['matched'] == matched and
         type(receipt['would_accept']) is int and receipt['would_accept'] == accepted, 'invalid totals')


def compare(a, b):
    """Compare valid receipts in execution order; return first change and counts."""
    def shape(receipt):
        need(type(receipt) is dict and type(receipt.get('windows')) is list, 'invalid receipt')
        result = []
        for w in receipt['windows']:
            need(type(w) is dict and all(k in w for k in ('i', 'p', 't', 'k', 'input_sha256')), 'invalid window')
            result.append({k: w[k] for k in ('i', 'p', 't', 'k', 'input_sha256')})
        return result
    sa, sb = shape(a), shape(b)
    validate(a, sa)
    validate(b, sb)
    need(sa == sb, 'comparison shape mismatch')
    counts = dict(input=0, layer=0, logits=0, choice=0, matched=0, would_accept=0)
    first = None
    def changed(kind, w, slot=None, layer=None):
        nonlocal first
        counts[kind] += 1
        if first is None:
            first = dict(kind=kind, window=w['i'], row=slot,
                         position=w['p']+slot if slot is not None else w['p'], layer=layer)
    for wa, wb in zip(a['windows'], b['windows']):
        for slot, (ra, rb) in enumerate(zip(wa['rows'], wb['rows'])):
            if ra['input_sha256'] != rb['input_sha256']:
                changed('input', wa, slot)
            for layer, (ha, hb) in enumerate(zip(ra['layer_sha256'], rb['layer_sha256'])):
                if ha != hb:
                    changed('layer', wa, slot, layer)
            if ra['logits_sha256'] != rb['logits_sha256']:
                changed('logits', wa, slot)
            if ra['pick_sha256'] != rb['pick_sha256']:
                changed('choice', wa, slot)
        for key in ('matched', 'would_accept'):
            if wa[key] != wb[key]:
                changed(key, wa)
    return dict(same=first is None, first=first, counts=counts)
