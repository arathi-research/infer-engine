"""One preflight on the caller's no-swap terminal, never the serving cgroup."""
import os
from pathlib import Path
import time

from deep256_campaign_guard import require


FLOOR = 2 << 30
_TARGET = 3 << 30
_STEP = 256 << 20
_RESERVE = 512 << 20
_COUNTERS = ('pswpin', 'pswpout', 'pgscan_direct', 'pgscan_kswapd', 'oom_kill')


def _host():
    with open('/proc/meminfo') as stream:
        sizes = {k.rstrip(':'): int(v)*1024 for k, v, *_ in map(str.split, stream)
                 if k in ('MemFree:', 'MemAvailable:')}
    with open('/proc/vmstat') as stream:
        counts = {k: int(v) for k, v in map(str.split, stream) if k in _COUNTERS}
    return dict(free=sizes['MemFree'], available=sizes['MemAvailable'],
                **{k: counts[k] for k in _COUNTERS})


def check_quiet(before, after):
    require(min(before['free'], after['free']) >= FLOOR and
            min(before['available'], after['available']) >= 16 << 30, 'insufficient physical headroom')
    require(all(before[k] == after[k] for k in _COUNTERS), 'swap, reclaim or OOM during admission')


def quiet():
    # One fixed observation, not a loop waiting for a favourable interval.
    start = _host()
    time.sleep(5)
    end = _host()
    check_quiet(start, end)
    return dict(start=start, end=end)


def final_check(start):
    end = _host()
    return dict(end=end, clean=all(start[k] == end[k] for k in _COUNTERS))


def _mapped(pid, weights):
    """Count the actual model VMAs; file-backed residency can change without a swap fault."""
    totals = dict.fromkeys(weights, 0)
    name = None
    with Path('/proc', str(pid), 'smaps').open(errors='replace') as stream:
        for line in stream:
            if line.startswith('Rss:'):
                if name in totals:
                    totals[name] += int(line.split()[1])*1024
                name = None
            elif '-' in line.split(None, 1)[0]:
                name = line.rstrip().split(None, 5)[-1]
    require(len(totals) == 2 and min(totals.values()) > 0, 'missing model mappings')
    return list(totals.values())


def _snapshot(group, scope, pid, weights):
    stat = group.stat()
    require([stat.st_dev, stat.st_ino] == scope[1:] and stat.st_uid == os.getuid() != 0 and
            (group/'memory.swap.max').read_text().strip() == '0', 'unprotected or replaced coordinator')
    values = {k: int(v) for k, v in map(str.split, (group/'memory.stat').read_text().splitlines())}
    return dict(host=_host(), mapped=_mapped(pid, weights), inactive=values['inactive_file'],
                file=values['file'], mapped_file=values['file_mapped'], shmem=values['shmem'],
                dirty=values['file_dirty']+values['file_writeback'], writes=values['pswpout'],
                reclaimed=values['pgsteal_proactive'])


def _budget(row):
    # Inactive and mapped are overlapping populations. Subtract the entire
    # mapped set, shmem, pending writes and a reserve, not just active file.
    cold = min(row['inactive'], row['file']) - row['mapped_file'] - row['shmem'] - row['dirty'] - _RESERVE
    return max(0, min(_TARGET-row['host']['free'], cold))


def _progress(first, current):
    require(all(b >= a for a, b in zip(first['mapped'], current['mapped'], strict=True)),
            'serving model residency declined during preparation')
    require(first['writes'] == current['writes'] and all(first['host'][k] == current['host'][k]
            for k in ('pswpout', 'oom_kill', 'pgscan_direct', 'pgscan_kswapd')),
            'concurrent host pressure during preparation')
    require(current['host']['available'] >= 16 << 30, 'insufficient host reserve')


def prepare(h, scope, pid, weights):
    name = h.guard.pidgroup(os.getpid())
    require(scope[0] == name and name.startswith(f'/user.slice/user-{os.getuid()}.slice/') and
            h.guard.pidgroup(pid) != name, 'wrong coordinator or serving group')
    group = h.guard.cgpath(name)
    first = current = _snapshot(group, scope, pid, weights)
    _progress(first, current)
    remaining = _budget(first)
    steps = []
    # memory.reclaim is best effort. A short write, EAGAIN or a failed
    # postcondition ends preparation; never fall back to global reclaim.
    while remaining > 0:
        size = min(_STEP, _budget(current), remaining)
        size -= size % os.sysconf('SC_PAGE_SIZE')
        if not size:
            break
        command = f'{size} swappiness=0'.encode()
        with (group/'memory.reclaim').open('wb', buffering=0) as control:
            require(os.fstat(control.fileno()).st_uid == os.getuid() and
                    group.stat().st_ino == scope[2], 'coordinator changed before reclaim')
            require(control.write(command) == len(command), 'incomplete file reclaim request')
        remaining -= size
        current = _snapshot(group, scope, pid, weights)
        _progress(first, current)
        steps.append(dict(requested=size, after=current))
    require(current['host']['free'] >= FLOOR, 'file-only headroom insufficient')
    return dict(before=first, steps=steps, after=current)
