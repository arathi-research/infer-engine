"""Fixed-exchange host backing replay. Counts payload bytes, not time."""
from collections import OrderedDict
import hashlib
from io import BytesIO
from pathlib import Path
import re
import struct

from deep256_campaign_trace import ARM, EVENTS, MAX_EVENTS
from deep256_panel import Invalid, need
from deep256_route_boundaries import _STARTUP

EVENTS_SHA256 = '7234e9d9de39a5d3be9d6d57161ea7f278039d54878ecb78570d5d0d63284cad'
PAIRS, BLOB = 40 * 256, 1_703_936
_INIT = (1, 40, 256, 9400, 2, 4, 1060320051, 1069547520, 96)
_UINT = re.compile(rb'0|[1-9][0-9]{0,19}')
_MIRRORS = (
    ('fifo_512_mib', (512 << 20) // BLOB),
    ('fifo_2_gib', (2 << 30) // BLOB),
    ('full_table', PAIRS),
)
_PRELOAD = 'initial_immutable_backing'
# Public 50: H2D bytes, D2H bytes, landings, forced landings and CPU rows.
_STOCK = ((1_985_085_440, 1_603_403_776, 157, 7, 6775), (144_834_560, 46_006_272, 55, 3, 815))


def _uint(token):
    need(_UINT.fullmatch(token) is not None, 'invalid event integer')
    value = int(token)
    need(value < 1 << 64, 'event integer overflow')
    return value


def _map_digest(slots):
    result = 14695981039346656037
    for byte in struct.pack(f'<{PAIRS}i', *slots):
        result = ((result ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return result


class _Mirror:
    def __init__(self, capacity, preloaded=()):
        self.capacity = capacity
        self.preloaded = frozenset(preloaded)
        self.held = OrderedDict()

    def has(self, pair):
        return pair in self.held or pair in self.preloaded

    def apply(self, entrant, victim):
        # Stock backing returns to the victim. The entrant's old backing is now supplemental.
        self.held.pop(victim, None)
        if self.capacity and entrant not in self.preloaded:
            if len(self.held) == self.capacity:
                self.held.popitem(last=False)
            self.held[entrant] = None

    def retained(self):
        return (len(self.held) + len(self.preloaded)) * BLOB


class _Section:
    def __init__(self, mirrors):
        self.kinds = [0, 0, 0]
        self.landings = self.forced = self.cold = self.rows = self.cpu_rows = 0
        self.arms = {}
        for name, arm in mirrors.items():
            resident = arm.retained()
            self.arms[name] = dict(saved_d2h_bytes=0, start_retained_bytes=resident,
                                   peak_retained_bytes=resident, end_retained_bytes=resident)

    def report(self, mirrors):
        h2d = (self.kinds[1] + self.kinds[2]) * BLOB
        d2h = self.kinds[2] * BLOB
        arms = {}
        for name, arm in mirrors.items():
            stats = self.arms[name]
            returned = d2h - stats['saved_d2h_bytes']
            arms[name] = dict(stats, h2d_bytes=h2d, d2h_bytes=returned, total_bytes=h2d+returned,
                              capacity_bytes=(arm.capacity+len(arm.preloaded))*BLOB)
        return dict(selected_by_kind=self.kinds, landings=self.landings, forced_landings=self.forced,
                    decode_rows=self.rows, cpu_rows=self.cpu_rows, initial_cold_victim_d2h_bytes=self.cold * BLOB,
                    stock=dict(h2d_bytes=h2d, d2h_bytes=d2h, total_bytes=h2d+d2h), **arms)


def _replay(raw, slots_expected=9400):
    # The pinned stream is the one independently validated against routes in public 50.
    # Rebuild residency and RAM changes here; do not reselect swaps or infer backing from residency.
    stream = BytesIO(raw)

    def record(limit=8192):
        line = stream.readline(limit+1)
        need(len(line) <= limit and (not line or line.endswith(b'\n')), 'invalid event line')
        return line[:-1].split(b' ') if line else ()

    def fields(tag, count, line=None):
        line = record() if line is None else line
        need(len(line) == count+1 and line[0] == tag, 'unexpected event record')
        return tuple(_uint(x) for x in line[1:])

    init = fields(b'INIT', 10)
    need(init[:3] == _INIT[:3] and init[3] == slots_expected and init[4:9] == _INIT[4:] and
         0 <= init[9] <= PAIRS, 'unsupported mirror trace settings')
    lag, interval, batch_cap, exchange_cap = init[4], init[5], init[8], init[9]
    line = record(128 << 10)
    need(len(line) == PAIRS+1 and line[0] == b'SLOTS', 'missing initial slots')
    slots = [-1 if x == b'-1' else _uint(x) for x in line[1:]]
    need(sorted(slot for slot in slots if slot >= 0) == list(range(slots_expected)), 'invalid initial slots')
    ram_bits = fields(b'RAM', PAIRS, record(128 << 10))
    pin = fields(b'PIN', PAIRS, record(128 << 10))
    usage = fields(b'USAGE', PAIRS, record(128 << 10))
    need(all(x <= 1 for x in ram_bits) and all(x <= 1 for x in pin) and
         all(x <= 0x7f7fffff or x == 0x80000000 for x in usage), 'invalid initial RAM, pin or usage map')
    ram = bytearray(ram_bits)
    cold = {pair for pair, slot in enumerate(slots) if slot >= 0 and not ram[pair]}
    mirrors = {name: _Mirror(capacity) for name, capacity in _MIRRORS}
    # Separate diagnostic: fill fixed host backing from the immutable source for all initially
    # unbacked GPU residents (including pinned slots). Allow full retention for the other pairs.
    preload = len(cold) * BLOB
    mirrors[_PRELOAD] = _Mirror(PAIRS-len(cold), cold)
    pending = []
    seq = rounds = snapshots = applied = age = 0
    map_hash = None
    sections = []

    def pre(line=None):
        nonlocal seq, map_hash
        ordinal, witness = fields(b'PRE', 2, line)
        if map_hash is None:
            map_hash = _map_digest(slots)
        need(ordinal == seq and witness == map_hash, 'wrong prelaunch residency')
        seq += 1

    def apply(section, forced, line=None):
        nonlocal age, applied, map_hash
        need(fields(b'APPLY', 3, line) == (forced, age, len(pending)), 'wrong publication boundary')
        section.landings += 1
        section.forced += forced
        applied += len(pending)
        for entrant, victim, slot, kind in pending:
            slots[entrant] = slot
            if kind == 2:
                ram[entrant], ram[victim] = 0, 1
                cold.discard(victim)
                for name, arm in mirrors.items():
                    arm.apply(entrant, victim)
                    stats = section.arms[name]
                    stats['end_retained_bytes'] = arm.retained()
                    stats['peak_retained_bytes'] = max(stats['peak_retained_bytes'], stats['end_retained_bytes'])
        pending.clear()
        age = 0
        map_hash = None

    for _ in _STARTUP:
        pre()
    for request in range(24):
        if request in (0, 1, 17, 23):
            section = _Section(mirrors)
            sections.append(section)
        need(fields(b'REQUEST', 1) == (request,), 'wrong trace request order')
        fields(b'DRAIN', 0)
        if pending:
            apply(section, 1)
        if request == 0:
            for _ in range(3):
                pre()
        lookups = 0
        line = record()
        while line and line[0] != b'END':
            if pending:
                age += 1
                if age == lag:
                    apply(section, 0, line)
                    line = record()
            pre(line)
            ordinal, width = fields(b'DEC', 2)
            rounds += 1
            need(ordinal == rounds and width in _STARTUP, 'wrong decode round')
            lookups += 40*8*width
            if rounds % interval == 0 and not pending:
                ordinal, _, selected, kept = fields(b'ROUND', 4)
                need(ordinal == rounds and kept <= selected <= batch_cap, 'wrong selection batch')
                snapshots += 1
                exchanged, picked = 0, set()
                for _ in range(selected):
                    entrant, victim, slot, gain, kind = fields(b'SWAP', 5)
                    need(entrant < PAIRS and victim < PAIRS and entrant != victim and
                         entrant // 256 == victim // 256 and entrant not in picked and victim not in picked and
                         slots[entrant] == -1 and slot < slots_expected and slots[victim] == slot and
                         not pin[victim] and gain <= 0x7f7fffff, 'invalid selected exchange')
                    picked.update((entrant, victim))
                    exchange = ram[entrant] and not ram[victim]
                    expected = (2 if exchanged < exchange_cap else 0) if exchange else 1
                    need(kind == expected, 'wrong RAM exchange kind')
                    section.kinds[kind] += 1
                    if kind:
                        slots[victim] = -1
                        pending.append((entrant, victim, slot, kind))
                    if kind == 2:
                        exchanged += 1
                        section.cold += victim in cold
                        for name, arm in mirrors.items():
                            if arm.has(victim):
                                section.arms[name]['saved_d2h_bytes'] += BLOB
                need(kept == len(pending), 'wrong kept exchange count')
                if kept:
                    map_hash = None
            line = record()
        ordinal, hits, entries, offloads, queued = fields(b'END', 5, line)
        need(ordinal == request and 0 <= hits <= entries == lookups and lookups and
             offloads == 0 and queued == len(pending), 'wrong native request summary')
        section.rows += entries
        section.cpu_rows += entries - hits
    need(not record(), 'unexpected trace tail')  # No invented publication after the terminal tool.
    timeline = dict(launches=seq, decode_windows=rounds, snapshots=snapshots, applied_swaps=applied,
                    pending_swaps=len(pending), staged_swaps=sum(sum(s.kinds[1:]) for s in sections))
    return [s.report(mirrors) for s in sections], timeline, preload


def _passes(section):
    stock, mirror = section['stock'], section['fifo_2_gib']
    return (stock['total_bytes'] > 0 and mirror['h2d_bytes'] <= stock['h2d_bytes'] and
            10 * mirror['total_bytes'] <= 9 * stock['total_bytes'])


def study(source: Path) -> dict:
    try:
        with (source/'comparison'/ARM/EVENTS).open('rb') as stream:
            raw = stream.read(MAX_EVENTS+1)
    except OSError:
        raise Invalid('unavailable mirror trace') from None
    need(0 < len(raw) <= MAX_EVENTS and hashlib.sha256(raw).hexdigest() == EVENTS_SHA256, 'changed mirror trace')
    (warm, a, b, tool), timeline, preload = _replay(raw)
    need(timeline == dict(launches=1105, decode_windows=1095, snapshots=273, applied_swaps=1261,
                          pending_swaps=0, staged_swaps=1261) and a['decode_rows']+b['decode_rows'] == 1_886_080,
         'unmatched public 49 timeline')
    for section, expected in zip((a, b), _STOCK, strict=True):
        stock = section['stock']
        need((stock['h2d_bytes'], stock['d2h_bytes'], section['landings'], section['forced_landings'],
              section['cpu_rows']) == expected, 'unmatched public 50 stock')
    return dict(events_sha256=EVENTS_SHA256, timeline=timeline, warm=warm, terminal_tool=tool,
                strata=[dict(a, writers=16), dict(b, writers=6)],
                diagnostic_preload=dict(host_fill_bytes=preload, extra_ram_bytes=preload,
                                        included_in_writer_transfer_bytes=False),
                screen=_passes(a) and _passes(b), timed=False, deployment=False)
