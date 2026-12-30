"""Independent validation of private native boundary receipts (version 1)."""

import hashlib
import json
import re


_MAX_FILE = 32 * 1024 * 1024
_MAX_LINE = 16384
_VOCAB = 248320
_STOPS = (248044, 248046)
_HEX = re.compile(r"[0-9a-f]+\Z")


def _integer(value, low, high):
    return type(value) is int and low <= value <= high


def _object(value, keys):
    if type(value) is not dict or set(value) != set(keys):
        raise ValueError("unexpected object fields")


def _hex(value, length):
    return type(value) is str and len(value) == length and _HEX.fullmatch(value) is not None


def _tokens(value, minimum=0, maximum=262144):
    return (type(value) is list and minimum <= len(value) <= maximum and
            all(_integer(v, 0, _VOCAB - 1) for v in value))


def _spec(spec):
    _object(spec, ('source', 'binary', 'model', 'policy', 'context', 'residency', 'requests'))
    if not _hex(spec['source'], 40) or any(not _hex(spec[k], 64) for k in ('binary', 'model', 'policy')):
        raise ValueError("invalid manifest digest")
    context = spec['context']
    if not _integer(context, 1, 262144):
        raise ValueError("invalid context")
    residency = spec['residency']
    if type(residency) is not list or len(residency) != 40:
        raise ValueError("invalid residency")
    for layer in residency:
        if (type(layer) is not list or len(layer) > 256 or
                any(not _integer(x, 0, 255) for x in layer) or len(set(layer)) != len(layer)):
            raise ValueError("invalid residency layer")
    requests = spec['requests']
    if type(requests) is not list or not requests or len(requests) > _MAX_FILE:
        raise ValueError("invalid requests")
    for request in requests:
        _object(request, ('prompt_ids', 'max_tokens'))
        if (not _tokens(request['prompt_ids'], 1, context - 1) or
                not _integer(request['max_tokens'], 1, 2147483647)):
            raise ValueError("invalid request")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=True, allow_nan=False).encode('utf-8')).hexdigest()


def binding_id(spec):
    _spec(spec)
    return digest(spec)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _records(data):
    if type(data) is not bytes or not data or len(data) > _MAX_FILE or not data.endswith(b'\n'):
        raise ValueError("invalid receipt size or termination")
    records = []
    previous = -1
    for line in data.splitlines(keepends=True):
        if len(line) > _MAX_LINE or not line.endswith(b'\n') or b'\r' in line:
            raise ValueError("invalid record framing")
        try:
            record = json.loads(line.decode('ascii'), object_pairs_hook=_pairs,
                                parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
            raise ValueError("invalid JSON record") from exc
        if type(record) is not dict or not _integer(record.get('ns'), 0, 2**64 - 1):
            raise ValueError("invalid record clock")
        if record['ns'] < previous:
            raise ValueError("clock rollback")
        previous = record['ns']
        records.append(record)
    return records


def _routes(value, width, residency):
    if not _hex(value, width * 40 * 8 * 4):
        raise ValueError("invalid routes encoding")
    index = 0
    for layer in residency:
        gpu = set(layer)
        for _ in range(width):
            seen = set()
            for _ in range(8):
                word = int(value[index:index + 4], 16)
                index += 4
                expert = word & 255
                if word > 511 or expert in seen or bool(word & 256) != (expert in gpu):
                    raise ValueError("invalid route or placement")
                seen.add(expert)


def validate_trace(spec, data: bytes, rows: list[dict]):
    binding = binding_id(spec)
    records = _records(data)
    if type(rows) is not list or len(rows) != len(spec['requests']):
        raise ValueError("output count mismatch")
    cursor = 0

    def take(event, fields):
        nonlocal cursor
        if cursor >= len(records):
            raise ValueError("truncated receipt")
        record = records[cursor]
        cursor += 1
        _object(record, ('event', 'ns', *fields))
        if record['event'] != event:
            raise ValueError("unexpected record")
        return record

    header = take('open', ('version', 'binding'))
    if type(header['version']) is not int or header['version'] != 1 or header['binding'] != binding:
        raise ValueError("binding or version mismatch")
    histories = []
    for generation, (request, row) in enumerate(zip(spec['requests'], rows), 1):
        prompt = request['prompt_ids']
        limit = min(request['max_tokens'], spec['context'] - len(prompt))
        _object(row, ('text', 'ids', 'prompt_tokens', 'completion_tokens', 'finish_reason', 'stop_id'))
        if (type(row['text']) is not str or not _tokens(row['ids'], 0, limit) or
                not _integer(row['prompt_tokens'], len(prompt), len(prompt)) or
                not _integer(row['completion_tokens'], len(row['ids']), len(row['ids']))):
            raise ValueError("invalid output row")
        begin = take('begin', ('generation', 'context', 'max_tokens', 'prompt_tokens'))
        for key, expected in (('generation', generation), ('context', spec['context']),
                              ('max_tokens', request['max_tokens']), ('prompt_tokens', len(prompt))):
            if type(begin[key]) is not int or begin[key] != expected:
                raise ValueError("begin mismatch")
        windows = []
        position = 0
        next_pick = None
        visible = []
        while position < len(prompt) or (next_pick not in _STOPS and len(visible) < limit):
            prompt_phase = position < len(prompt)
            if not prompt_phase:
                if next_pick is None:
                    raise ValueError("missing prediction")
                visible.append(next_pick)
                if len(visible) == limit:
                    break
            window = take('window', ('generation', 'phase', 'position', 'width', 'inputs', 'picks', 'commit', 'routes'))
            width = window['width']
            max_width = min(8, len(prompt) - position) if prompt_phase else 1
            if (not _integer(window['generation'], generation, generation) or
                    not _integer(window['position'], position, position) or
                    not _integer(width, max_width, max_width) or
                    not _integer(window['commit'], width, width) or
                    window['phase'] != ('prompt' if prompt_phase else 'decode') or
                    not _tokens(window['inputs'], width, width) or
                    not _tokens(window['picks'], width, width)):
                raise ValueError("invalid window")
            expected = prompt[position:position + width] if prompt_phase else [next_pick]
            if window['inputs'] != expected:
                raise ValueError("input history mismatch")
            _routes(window['routes'], width, spec['residency'])
            next_pick = window['picks'][-1]
            position += width
            windows.append(window)
        stopped = next_pick in _STOPS
        reason = 'stop' if stopped else ('context' if limit < request['max_tokens'] else 'length')
        stop_id = next_pick if stopped else None
        pending = None if stopped else visible[-1]
        fence = take('fence', ('generation', 'committed', 'pending', 'finish_reason', 'stop_id'))
        if (not _integer(fence['generation'], generation, generation) or
                not _integer(fence['committed'], position, position) or
                type(fence['pending']) is not type(pending) or fence['pending'] != pending or
                fence['finish_reason'] != reason or type(fence['stop_id']) is not type(stop_id) or
                fence['stop_id'] != stop_id or row['ids'] != visible or
                row['finish_reason'] != reason or type(row['stop_id']) is not type(stop_id) or
                row['stop_id'] != stop_id):
            raise ValueError("terminal mismatch")
        histories.append(windows)
    close = take('close', ('requests',))
    if not _integer(close['requests'], len(histories), len(histories)) or cursor != len(records):
        raise ValueError("invalid close")
    return histories


def compare_equal_history(control, candidate):
    """Find the first differing window row; timestamps are deliberately ignored."""
    for request in range(max(len(control), len(candidate))):
        if request >= len(control) or request >= len(candidate):
            return {'request': request, 'position': 0, 'field': 'requests'}
        left, right = control[request], candidate[request]
        for index in range(max(len(left), len(right))):
            if index >= len(left) or index >= len(right):
                window = left[index] if index < len(left) else right[index]
                return {'request': request, 'position': window['position'], 'field': 'width'}
            a, b = left[index], right[index]
            position = min(a['position'], b['position'])
            if a['phase'] != b['phase']:
                return {'request': request, 'position': position, 'field': 'requests'}
            for field in ('width', 'commit'):
                if a[field] != b[field]:
                    return {'request': request, 'position': position, 'field': field}
            for offset in range(a['width']):
                if a['inputs'][offset] != b['inputs'][offset]:
                    return {'request': request, 'position': position + offset, 'field': 'inputs'}
                for layer in range(40):
                    start = (layer * a['width'] + offset) * 32
                    if a['routes'][start:start + 32] != b['routes'][start:start + 32]:
                        return {'request': request, 'position': position + offset, 'field': 'routes'}
                if a['picks'][offset] != b['picks'][offset]:
                    return {'request': request, 'position': position + offset, 'field': 'picks'}
    return None
