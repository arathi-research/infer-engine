"""Read-only fixed-capacity placement replay. Never launch, fetch, or install a profile."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import deep256_coding_routes as routes
from deep256_panel import Invalid, need
import deep256_route_boundaries as boundaries
import deep256_static_residency as ranking


def _masks(order):
    resident = [0] * ranking.LAYERS
    for pos in range(ranking.SLOTS):
        layer, expert = divmod(order[pos], ranking.EXPERTS)
        resident[layer] |= 1 << expert
    return resident


class _Slice:
    """One bit per routed expert per physical dispatch, not one row per token."""
    def __init__(self, resident):
        self.resident = resident
        self.groups = [[] for _ in resident]
        self.counts = {}
        self.flags = 0

    def flag(self, layer, expert, state):
        bit = 1 << expert
        need(state == int(bool(self.resident[layer] & bit)), 'profile disagrees with native residency')
        self.flags += 1
        return bit

    def record(self, layer, expert, rows, state, first):
        bit = self.flag(layer, expert, state)
        windows = self.groups[layer]
        if first:
            windows.append(bit)
        else:
            windows[-1] |= bit
        key = layer * ranking.EXPERTS + expert
        pair = self.counts.get(key)
        if pair is None:
            self.counts[key] = [1, rows]
        else:
            pair[0] += 1
            pair[1] += rows

    def active(self, resident):
        return sum(bool(mask & ~hot) for hot, masks in zip(resident, self.groups, strict=True) for mask in masks)


def _request(stream, resident, windows, prefix, total_width):
    data = _Slice(resident)
    observed = boundaries._region(stream, windows, prefix, on_entry=data.record)
    need(sum(int(key)*count for key, count in observed['widths'].items()) == total_width and
         sum(map(len, data.groups)) == observed['layer_windows'], 'route width or physical group mismatch')
    return data


def _tool_flags(stream, resident):
    # The source replay has already validated this final, possibly truncated
    # request. Match complete residency fields only. Never count them as work.
    data = _Slice(resident)
    while line := boundaries._line(stream):
        head, _, body = line.partition(' | ')
        if body:
            layer = int(head.split(' ', 1)[0])
            for field in re.finditer(r'(?:^| )([0-9]+):[0-9]+:([012])(?= |\n|$)', body):
                data.flag(layer, int(field[1]), int(field[2]))
    return data.flags


def _control(path):
    need(path.stat().st_size == ranking.PAIRS * 8 + 24, 'wrong profile size')
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == routes.PROFILE, 'not the original expert profile')
    order = ranking.read_profile(raw)
    need(ranking.encode_profile(order) == raw, 'native profile does not round-trip')
    return order


def evaluate(capture, profile):
    order = _control(profile)
    hot = _masks(order)
    with routes.source(capture) as (stream, saved, original):
        start = stream.tell()
        stream.seek(0)
        startup = _Slice(hot)
        boundaries._region(stream, len(boundaries._STARTUP), boundaries._STARTUP, on_entry=startup.record)
        need(stream.tell() == start, 'startup route boundary drift')
        prompt = _request(stream, hot, 3, (12, 12, 3), 27)
        n, width = boundaries._shape(saved['warm'])
        decode = _request(stream, hot, n, (1,), width)
        bounds = original['writer_range']
        need(stream.tell() == bounds['start'], 'wrong writer start')
        writers = []
        for index, row in enumerate(saved['cases']):
            n, width = boundaries._shape(row)
            writers.append(_request(stream, hot, n, (1,), width))
            boundaries._cut(stream, saved['route_offsets'][index+2])
            if index == 15:
                training = [item.counts for item in writers]
                candidate = ranking.learn(order, training)
                encoded = ranking.encode_profile(candidate)
                need(ranking.read_profile(encoded) == candidate, 'invalid candidate permutation')
        need(stream.tell() == bounds['end'] and len(writers) == 22, 'wrong writer end')
        tool_flags = _tool_flags(stream, hot)
    transfer = [item.counts for item in writers[16:]]
    warm = [prompt.counts, decode.counts]
    new_hot = _masks(candidate)
    need(all(a.bit_count() == b.bit_count() for a, b in zip(hot, new_hot, strict=True)), 'changed layer capacity')
    windows = [(item.active(hot), item.active(new_hot)) for item in (*writers, prompt, decode)]
    result = ranking.evaluate(order, candidate, training, transfer, warm, windows)
    control = original['replay']['policies']['cpu_only']
    distinct = sum(item.flags for item in writers)
    groups = sum(sum(map(len, item.groups)) for item in writers)
    weighted = sum(n for item in writers for _, n in item.counts.values())
    need(distinct == sum(control['distinct'].values()) and weighted == sum(control['entries'].values()) and
         groups == original['replay']['layer_windows'] and
         sum(result[k]['control']['distinct_misses'] for k in ('training', 'transfer')) == control['distinct']['cpu'] and
         sum(result[k]['control']['weighted_misses'] for k in ('training', 'transfer')) == control['entries']['cpu'],
         'unmatched coding control')
    for case, row, expected in zip(result['warm']['cases'], warm, (843, 158), strict=True):
        need(case['control']['weighted_misses'] == expected, 'wrong short control misses')
        case['changed_entries'] = sum(rows for key, (_, rows) in row.items()
                                      if (hot[key // 256] ^ new_hot[key // 256]) & (1 << (key % 256)))
    result.update(profile_sha256=routes.PROFILE, candidate_sha256=hashlib.sha256(encoded).hexdigest(),
                  capture_sha256=routes.NATIVE, writer_sha256=bounds['sha256'], slots=ranking.SLOTS,
                  flags_checked=distinct+startup.flags+prompt.flags+decode.flags+tool_flags,
                  writer_dispatches=distinct, writer_groups=groups, writer_entries=weighted, deployment=False)
    return result, (order, candidate, transfer, warm)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('profile', type=Path)
    args = parser.parse_args()
    try:
        report, _ = evaluate(args.capture.absolute(), args.profile)
        print(json.dumps(report, allow_nan=False, sort_keys=True, separators=(',', ':')))
    except (Invalid, OSError, ValueError, RuntimeError, LookupError, TypeError, AttributeError, OverflowError):
        print('Residency replay rejected: invalid or unavailable evidence.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
