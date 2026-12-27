"""Bind a buffered native route stream to the ordered writer receipts."""
import re

from deep256_panel import Invalid, need
from deep256_replay_routes import LAYERS, MAX_LAYER_WINDOWS, MAX_LINE, TOP_K, _consume, replay

_WRITERS = 22
_BUFFER = 4096
_MAX_WIDTH = 12
_STARTUP = (1, 2, 3, 4, 5, 6, 12)
_MS = r'(?:0|[1-9][0-9]*)'
_HEADER = re.compile('strata serve: window warm-up: ms per width '
                     + ' '.join(fr'{width}:{_MS}' for width in _STARTUP)
                     + fr', total {_MS} ms')
_HEADER_LINE = re.compile(r'^[ \t]*strata[ \t]+serve:[ \t]*window[ \t]+warm-up\b[^\n]*', re.M)
_WIDTH = re.compile(r'0 ([1-9]|1[0-2]) ')
_UINT = re.compile(r'0|[1-9][0-9]{0,2}')


def _shape(row):
    need(isinstance(row, dict) and isinstance(row.get('native'), dict), 'invalid route receipt')
    out, native = row.get('out'), row['native']
    offered = native.get('draft_n', 0)
    accepted = native.get('draft_n_accepted', 0)
    need(('draft_n' in native) == ('draft_n_accepted' in native) and
         all(type(n) is int for n in (out, offered, accepted)) and
         0 <= accepted <= offered and accepted < out, 'invalid route receipt counters')
    windows = out - accepted
    need(windows <= MAX_LAYER_WINDOWS // LAYERS and offered <= (_MAX_WIDTH - 1) * (windows - 1),
         'invalid route window counts')
    return windows, windows + offered


def _line(stream):
    raw = stream.readline(MAX_LINE + 1)
    need(len(raw) <= MAX_LINE, 'invalid route line')
    try:
        return raw.decode('ascii')
    except UnicodeDecodeError:
        raise Invalid('invalid route line') from None


def _region(stream, windows, initial_widths):
    for i in range(windows):
        for layer in range(LAYERS):
            line = _line(stream)
            if layer == 0 and i < len(initial_widths):
                need(line.startswith(f'0 {initial_widths[i]} '), 'unexpected route window width')
            yield line


def _cut(stream, observed):
    boundary = stream.tell()
    need(observed <= boundary <= observed + _BUFFER, 'route boundary disagrees with observation')
    return boundary


def _number(text, low, high):
    if _UINT.fullmatch(text) is not None:
        value = int(text)
        if low <= value <= high:
            return value
    return None


def _prefix_number(text, low, high, excluded=()):
    return any(value not in excluded and str(value).startswith(text) for value in range(low, high + 1))


def _tail_prefix(text, layer, width):
    """Check that an unterminated record can be extended to a native line."""
    fields = text.split(' ')
    for i, wanted in enumerate((str(layer), str(width))):
        if i == len(fields) - 1:
            return wanted.startswith(fields[i])
        if fields[i] != wanted:
            return False
    if len(fields) == 3:
        return _prefix_number(fields[2], TOP_K, TOP_K * width)
    distinct = _number(fields[2], TOP_K, TOP_K * width)
    if distinct is None:
        return False
    if len(fields) == 4:
        return _prefix_number(fields[3], 0, distinct)
    misses = _number(fields[3], 0, distinct)
    if misses is None:
        return False
    if len(fields) == 5:
        return '|'.startswith(fields[4])
    remaining = distinct - (len(fields) - 6) - 1
    if fields[4] != '|' or remaining < 0:
        return False
    seen = set()
    rows = TOP_K * width
    for token in fields[5:-1]:
        parts = token.split(':')
        if len(parts) != 3:
            return False
        expert = _number(parts[0], 0, 255)
        n = _number(parts[1], 1, width)
        state = _number(parts[2], 0, 1)
        if expert is None or expert in seen or n is None or state is None:
            return False
        seen.add(expert)
        rows -= n
        misses -= state == 0
    parts = fields[-1].split(':')
    if len(parts) > 3:
        return False
    if len(parts) == 1:
        if not _prefix_number(parts[0], 0, 255, seen):
            return False
    else:
        expert = _number(parts[0], 0, 255)
        if expert is None or expert in seen:
            return False
    low, high = max(1, rows - remaining * width), min(width, rows - remaining)
    for state in (0, 1):
        if not 0 <= misses - (state == 0) <= remaining:
            continue
        if len(parts) == 1 and low <= high:
            return True
        if len(parts) == 2 and _prefix_number(parts[1], low, high):
            return True
        if len(parts) == 3 and _number(parts[1], low, high) is not None and str(state).startswith(parts[2]):
            return True
    return False


def _tool(stream, size, observed, windows, total_width):
    complete, widths, width, tail = 0, 0, None, ''

    def lines():
        nonlocal complete, widths, width, tail
        for i in range(windows):
            for layer in range(LAYERS):
                line = _line(stream)
                if not line.endswith('\n'):
                    need(i > 0, 'missing emitted tool delimiter')
                    tail = line
                    return
                if layer == 0:
                    match = _WIDTH.match(line)
                    need(match is not None, 'invalid tool route window')
                    width = int(match[1])
                    need(i > 0 or width == 1, 'unexpected first tool window width')
                    widths += width
                complete += 1
                yield line
            if i == 0:
                need(stream.tell() <= observed, 'missing emitted tool delimiter')

    _consume(lines(), 0, validate_prefix=True)
    need(stream.tell() == size, 'extra tool route data')
    whole, layer = divmod(complete, LAYERS)
    remaining = windows - whole - bool(layer)
    want = total_width - widths
    if tail and not layer:
        # The new window's width may be only partly present in the last line.
        lo = max(1, want - _MAX_WIDTH * (remaining - 1))
        hi = min(_MAX_WIDTH, want - (remaining - 1))
        need(any(_tail_prefix(tail, 0, w) for w in range(lo, hi + 1)), 'invalid tool route tail')
    else:
        need(remaining <= want <= _MAX_WIDTH * remaining, 'tool route width mismatch')
        need(not tail or _tail_prefix(tail, layer, width), 'invalid tool route tail')

    if complete < windows * LAYERS:
        need(size == observed, 'partial tool route after final observation')
        # Even with one-digit widths, counts and eight one-digit entries,
        # missing lines take 58 bytes plus a byte for layer indices >= 10.
        missing = windows * LAYERS - complete
        two_digit_layers = (LAYERS - 10) * (windows - whole - 1) + LAYERS - max(layer, 10)
        minimum = 58 * missing + two_digit_layers - min(len(tail), 57 + (layer >= 10))
        need(minimum <= _BUFFER, 'tool route tail exceeds buffering')


def split(stream, rows, offsets, log):
    """Return the writer byte range and 22 unmodified replay reports.

    Request counts determine the only possible cuts; OS byte observations
    independently bound them. The tool must witness a complete first window
    after the last writer, even if its own final window was not flushed.
    """
    need(stream.tell() == 0, 'route stream must start at zero')
    need(isinstance(rows, list) and len(rows) == _WRITERS + 2, 'invalid route receipt count')
    need(isinstance(offsets, list) and len(offsets) == _WRITERS + 3 and
         all(type(n) is int and n >= 0 for n in offsets) and
         all(a <= b for a, b in zip(offsets, offsets[1:])), 'invalid route observations')
    need(isinstance(log, str), 'invalid route startup log')
    headers = _HEADER_LINE.finditer(log)
    header = next(headers, None)
    need(header is not None and _HEADER.fullmatch(header[0]) is not None and
         next(headers, None) is None, 'missing or malformed route startup header')
    shapes = [_shape(row) for row in rows]
    stream.seek(0, 2)
    size = _cut(stream, offsets[-1])
    stream.seek(0)

    startup = replay(_region(stream, len(_STARTUP), _STARTUP))
    need(not startup['policies']['cpu_only']['entries']['skipped'], 'skipped startup routes')
    _cut(stream, offsets[0])
    reports = []
    for i, (windows, total_width) in enumerate(shapes[:-1]):
        report = replay(_region(stream, windows, (1,)), fraction=0.15)
        need(not report['policies']['cpu_only']['entries']['skipped'], 'skipped request routes')
        need(report['windows'] == windows and
             sum(int(w) * n for w, n in report['widths'].items()) == total_width, 'request route width mismatch')
        boundary = _cut(stream, offsets[i + 1])
        if i == 0:
            start = boundary
        else:
            reports.append(report)
    _tool(stream, size, offsets[-1], *shapes[-1])
    return start, boundary, reports
