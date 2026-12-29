"""Global kernel observations, not pinned-memory eligibility or reclaim attribution."""
from collections.abc import Sequence
from hashlib import sha256
from itertools import pairwise
import json
import os
from pathlib import Path
import re
import stat
import time

import deep256_paging_fences as fences
from deep256_panel import _json, digest, need


_SECOND = 1_000_000_000
_SECONDS = 60
_TWO_MIB = 2 << 20
_TARGET_BYTES = 65 << 28  # 16.25 GiB
_MAX_BYTES = 1 << 20
_PROC = Path('/proc')
_THP = Path('/sys/kernel/mm/transparent_hugepage')
_SCHEMA = 'reclaim-baseline-v1'
_SHA = re.compile(r'[0-9a-f]{64}')
_ZONE = re.compile(r'Node\s+([0-9]+),\s+zone\s+(\S+)\s+(.+)')

_SWAP = ('pswpin', 'pswpout')
_VM_REQUIRED = (*_SWAP, 'pgscan_kswapd', 'pgscan_direct', 'pgsteal_kswapd', 'pgsteal_direct',
                'compact_stall', 'thp_fault_alloc')
_VM = (*_VM_REQUIRED, 'compact_success', 'compact_fail', 'thp_fault_fallback',
       'thp_collapse_alloc', 'thp_collapse_alloc_failed', 'thp_file_alloc')
_MEM_REQUIRED = ('MemFree', 'MemAvailable', 'Cached', 'Dirty', 'Writeback', 'Shmem')
_MEM = (*_MEM_REQUIRED, 'Buffers', 'Active(file)', 'Inactive(file)', 'SReclaimable',
        'SwapCached', 'SwapTotal', 'SwapFree', 'AnonHugePages', 'FileHugePages', 'ShmemHugePages')
_PSI = ('some', 'full')
_MODES = {'enabled': ('always', 'madvise', 'never'),
          'defrag': ('always', 'defer', 'defer+madvise', 'madvise', 'never')}


def _now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def _read(path):
    try:
        return path.read_text(encoding='ascii')
    except OSError:
        return ''  # Missing observations are never zero-filled.
    except UnicodeError:
        need(False, 'invalid kernel observation')


def _uint(n):
    return type(n) is int and 0 <= n < 1 << 64


def _number(text):
    need(text.isascii() and text.isdigit() and len(text) <= 20, 'invalid kernel number')
    n = int(text)
    need(_uint(n), 'invalid kernel number')
    return n


def _fields(text, keys, *, kib=False):
    fields = dict.fromkeys(keys)
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        key = parts[0].removesuffix(':') if kib else parts[0]
        if key not in fields:
            continue
        valid = len(parts) == 2 if not kib else len(parts) == 3 and parts[0] == key + ':' and parts[2] == 'kB'
        need(valid and fields[key] is None, 'invalid kernel field')
        fields[key] = _number(parts[1])
    return fields


def _pressure(text):
    fields = dict.fromkeys(_PSI)
    for line in text.splitlines():
        kind, _, values = line.partition(' ')
        if kind in fields:
            total = [v for v in values.split() if v.startswith('total=')]
            need(fields[kind] is None and len(total) == 1, 'invalid memory PSI total')
            fields[kind] = _number(total[0][len('total='):])
    return fields


def _normal_blocks(text):
    counts = None
    nodes = set()
    for line in text.splitlines():
        match = _ZONE.fullmatch(line)
        need(match is not None, 'invalid buddy zone row')
        node, zone, raw = match.groups()
        if zone != 'Normal':
            continue
        node = _number(node)
        values = raw.split()
        need(node not in nodes and 0 < len(values) <= 64, 'invalid Normal buddy roster')
        nodes.add(node)
        if counts is None:
            counts = [_number(v) for v in values]
        else:
            need(len(values) == len(counts), 'inconsistent Normal buddy orders')
            for i, v in enumerate(values):
                counts[i] += _number(v)
    return counts


def _mode(text, choices):
    if not text:
        return None
    modes = re.findall(r'\[([^\[\]\s]+)\]', text)
    need(len(modes) == 1 and modes[0] in choices, 'invalid THP mode')
    return modes[0]


def _boot(proc):
    value = _read(proc/'sys/kernel/random/boot_id').strip()
    if value:
        need(fences._BOOT.fullmatch(value), 'invalid kernel boot observation')
        return digest(value)


def _sample(proc, thp, page_size):
    start = _now()
    boot = _boot(proc)
    vmstat = _fields(_read(proc/'vmstat'), _VM)
    meminfo = _fields(_read(proc/'meminfo'), _MEM, kib=True)
    psi = _pressure(_read(proc/'pressure/memory'))
    blocks = _normal_blocks(_read(proc/'buddyinfo'))
    modes = {key: _mode(_read(thp/key), choices) for key, choices in _MODES.items()}
    vmstat_after = _fields(_read(proc/'vmstat'), _VM)
    boot_after = _boot(proc)
    return dict(start_ns=start, end_ns=_now(), boot_before=boot, boot_after=boot_after,
                page_size_bytes=page_size, vmstat=vmstat, vmstat_after=vmstat_after,
                meminfo_kib=meminfo, psi_total_us=psi, normal_buddy_blocks_by_order=blocks,
                thp_modes=modes)


def sample() -> dict:
    """One stock-independent boundary; timestamps are CLOCK_BOOTTIME nanoseconds."""
    return _sample(_PROC, _THP, os.sysconf('SC_PAGE_SIZE'))


def _optional_sha(value):
    return value is None or isinstance(value, str) and _SHA.fullmatch(value)


def _validate(row):
    need(isinstance(row, dict) and row.keys() == {'start_ns', 'end_ns', 'boot_before', 'boot_after',
         'page_size_bytes', 'vmstat', 'vmstat_after', 'meminfo_kib', 'psi_total_us',
         'normal_buddy_blocks_by_order', 'thp_modes'}, 'invalid kernel boundary')
    need(_uint(row['start_ns']) and _uint(row['end_ns']) and _optional_sha(row['boot_before'])
         and _optional_sha(row['boot_after']), 'invalid kernel boundary coordinates')
    page = row['page_size_bytes']
    need(_uint(page) and 0 < page <= _TWO_MIB and page & (page - 1) == 0, 'invalid base page size')
    for field, keys in (('vmstat', _VM), ('vmstat_after', _VM), ('meminfo_kib', _MEM), ('psi_total_us', _PSI)):
        values = row[field]
        need(isinstance(values, dict) and values.keys() == set(keys)
             and all(v is None or _uint(v) for v in values.values()), 'invalid kernel field roster')
    buddy = row['normal_buddy_blocks_by_order']
    need(buddy is None or isinstance(buddy, list) and 0 < len(buddy) <= 64 and all(map(_uint, buddy)),
         'invalid Normal buddy counts')
    modes = row['thp_modes']
    need(isinstance(modes, dict) and modes.keys() == _MODES.keys()
         and all(v is None or v in _MODES[k] for k, v in modes.items()), 'invalid THP modes')


def _delta(values):
    first = prev = None
    missing = False
    for value in values:
        if value is None:
            missing = True
            continue
        if prev is None:
            first = value
        elif value < prev:
            return None, True
        prev = value
    return (None if missing or first is None else prev - first), False


def _ranges(values):
    it = iter(values)
    low = high = next(it)
    if low is not None:
        for value in it:
            if value is None:
                return None, None
            low, high = min(low, value), max(high, value)
    return low, high


def _clean_proxy(mem):
    cached, shmem, dirty, writeback = (mem[k] for k in ('Cached', 'Shmem', 'Dirty', 'Writeback'))
    if None not in (cached, shmem, dirty, writeback):
        return max(0, cached - shmem - dirty - writeback)


def _large_free(row):
    counts, page = row['normal_buddy_blocks_by_order'], row['page_size_bytes']
    if counts is not None:
        return sum(n * (page << order) for order, n in enumerate(counts) if page << order >= _TWO_MIB)


def summarize(rows) -> dict:
    """Summarize ordered raw samples; phase deltas do not require a fixed sampling cadence.

    Null deltas indicate missing readings, reset, boot change or invalid ordering.
    Gauge extrema cover sampled instants, not the intervening unsampled spans.
    Quiet means no swap movement with complete observations and sub-two-second gaps;
    it is not a statement about process identity or other kernel activity.
    """
    need(isinstance(rows, Sequence) and len(rows) >= 2, 'at least two kernel samples are required')
    for row in rows:
        _validate(row)
    boot = rows[0]['boot_before']
    same_boot = boot is not None and all(r['boot_before'] == r['boot_after'] == boot for r in rows)
    ordered = (all(r['start_ns'] < r['end_ns'] for r in rows)
               and all(a['end_ns'] <= b['start_ns'] for a, b in pairwise(rows)))
    max_gap = max(b['end_ns'] - a['start_ns'] for a, b in pairwise(rows)) if ordered else None
    vm, psi = dict.fromkeys(_VM), dict.fromkeys(_PSI)
    resets = []
    if same_boot and ordered:
        for key in _VM:
            vm[key], reset = _delta(r[edge][key] for r in rows for edge in ('vmstat', 'vmstat_after'))
            if reset:
                resets.append(key)
        for key in _PSI:
            psi[key], reset = _delta(r['psi_total_us'][key] for r in rows)
            if reset:
                resets.append('psi_' + key)
    min_mem, max_mem = {}, {}
    for key in _MEM:
        min_mem[key], max_mem[key] = _ranges(r['meminfo_kib'][key] for r in rows)
    proxy_low, proxy_high = _ranges(_clean_proxy(r['meminfo_kib']) for r in rows)
    buddy_low, buddy_high = _ranges(map(_large_free, rows))
    coverage = not resets and all(vm[k] is not None for k in _VM_REQUIRED) and all(v is not None for v in psi.values())
    gauges = (all(min_mem[k] is not None for k in _MEM_REQUIRED) and buddy_low is not None
              and all(r['page_size_bytes'] == rows[0]['page_size_bytes'] for r in rows))
    return dict(samples=len(rows), boot_stable=same_boot, time_ordered=ordered,
                duration_ns=rows[-1]['end_ns'] - rows[0]['start_ns'] if ordered else None,
                max_gap_ns=max_gap, counter_coverage=coverage, counter_resets=resets, gauge_coverage=gauges,
                vmstat_delta=vm, psi_delta_us=psi, meminfo_min_kib=min_mem, meminfo_max_kib=max_mem,
                clean_file_cache_proxy_min_kib=proxy_low, clean_file_cache_proxy_max_kib=proxy_high,
                normal_buddy_min_2mib_bytes=buddy_low, normal_buddy_max_2mib_bytes=buddy_high,
                free_large_blocks_cover_16_25_gib=(buddy_low >= _TARGET_BYTES if buddy_low is not None else None),
                thp_modes={k: sorted({r['thp_modes'][k] for r in rows if r['thp_modes'][k] is not None})
                           for k in _MODES},
                thp_modes_complete=all(None not in r['thp_modes'].values() for r in rows),
                quiet=bool(coverage and gauges and max_gap < 2 * _SECOND and all(vm[k] == 0 for k in _SWAP)))


def _project_stock(row):
    fences._validate(row)
    worker = row['worker']
    projected = {k: row[k] for k in ('start_ns', 'end_ns')}
    for k in ('before', 'after'):
        edge = row[k]
        bound = fences._binding(edge, worker)
        projected[k] = dict(boot=digest(edge['boot']) if edge['boot'] is not None else None,
                            identity=digest(bound) if bound is not None else None, pages=edge['vmstat_pages'])
    return projected


def _tick():
    before = _project_stock(fences.sample())
    kernel = sample()
    after = _project_stock(fences.sample())
    return dict(stock_before=before, kernel=kernel, stock_after=after)


def capture(destination: Path):
    """Reserve one private destination, then observe 61 ticks on an absolute 1 Hz schedule."""
    fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w', encoding='ascii') as out:
        rows = [_tick()]
        anchor = rows[0]['stock_before']['start_ns']
        for i in range(1, _SECONDS + 1):
            left = anchor + i * _SECOND - _now()
            if left > 0:
                time.sleep(left / _SECOND)
            rows.append(_tick())
        json.dump(dict(schema=_SCHEMA, samples=rows, sha256=digest(rows)), out, sort_keys=True,
                  allow_nan=False, separators=(',', ':'))
        out.write('\n')
        out.flush()
        os.fchmod(fd, 0o400)
        os.fsync(fd)


def _stock_edges(row):
    need(isinstance(row, dict) and row.keys() == {'start_ns', 'end_ns', 'before', 'after'}
         and _uint(row['start_ns']) and _uint(row['end_ns']), 'invalid stock fence')
    for key in ('before', 'after'):
        edge = row[key]
        need(isinstance(edge, dict) and edge.keys() == {'boot', 'identity', 'pages'}
             and _optional_sha(edge['boot']) and _optional_sha(edge['identity'])
             and (edge['identity'] is None or edge['boot'] is not None)
             and (edge['pages'] is None or fences._pair(edge['pages'])), 'invalid stock fence edge')
        yield edge


def _passive(rows):
    for row in rows:
        need(isinstance(row, dict) and row.keys() == {'stock_before', 'kernel', 'stock_after'},
             'invalid passive observation')
    kernel = [r['kernel'] for r in rows]
    result = summarize(kernel)
    edges = [edge for r in rows for k in ('stock_before', 'stock_after') for edge in _stock_edges(r[k])]
    boot = kernel[0]['boot_before']
    synced = result['boot_stable'] and all(edge['boot'] == boot for edge in edges)
    first = edges[0]['identity']
    stable = synced and first is not None and all(edge['identity'] == first for edge in edges)

    anchor = prev_start = prev_end = rows[0]['stock_before']['start_ns']
    ordered, slots, max_gap = result['time_ordered'], True, 0
    for i, r in enumerate(rows):
        before, k, after = r['stock_before'], r['kernel'], r['stock_after']
        start, end = before['start_ns'], after['end_ns']
        ordered &= (prev_end <= start < before['end_ns'] <= k['start_ns'] < k['end_ns']
                    <= after['start_ns'] < end)
        due = anchor + i * _SECOND
        slots &= due <= start and end < due + _SECOND
        if i:
            max_gap = max(max_gap, end - prev_start)
        prev_start, prev_end = start, end
    cadence = ordered and slots and max_gap < 2 * _SECOND

    def paging(index, key):
        for i, k in enumerate(kernel):
            a, b, c, d = (edges[4*i+j]['pages'] for j in range(4))
            yield a[index] if a is not None else None
            yield b[index] if b is not None else None
            yield k['vmstat'][key]
            yield k['vmstat_after'][key]
            yield c[index] if c is not None else None
            yield d[index] if d is not None else None

    swap = {k: _delta(paging(i, k))[0] if synced and ordered else None for i, k in enumerate(_SWAP)}
    quiet = result['quiet'] and stable and cadence and all(v == 0 for v in swap.values())
    return dict(result, quiet=quiet, identity_stable=stable, cadence_complete=cadence,
                passive_duration_ns=prev_end - anchor if ordered else None,
                passive_max_gap_ns=max_gap if ordered else None, passive_swap_delta_pages=swap,
                screen=quiet and result['free_large_blocks_cover_16_25_gib'] is True)


def study(source: Path) -> dict:
    try:
        fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, 'rb') as file:
            st = os.fstat(fd)
            need(stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o400
                 and st.st_uid == os.geteuid() and st.st_size <= _MAX_BYTES, 'unsealed reclaim census')
            raw = file.read(_MAX_BYTES + 1)
    except OSError:
        need(False, 'unavailable reclaim census')
    need(len(raw) <= _MAX_BYTES, 'oversized reclaim census')
    data = _json(raw)
    need(isinstance(data, dict) and data.keys() == {'schema', 'samples', 'sha256'} and data['schema'] == _SCHEMA
         and isinstance(data['samples'], list) and len(data['samples']) == _SECONDS + 1,
         'incomplete reclaim census')
    rows = data['samples']
    result = _passive(rows)
    need(data['sha256'] == digest(rows), 'reclaim evidence changed')
    return dict(result, source_sha256=sha256(raw).hexdigest())
