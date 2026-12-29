"""Free cache only for three pinned loader artifacts closed by the serving worker."""
from contextlib import ExitStack
import os
from pathlib import Path
import stat
import time

from deep256_campaign_guard import require


FLOOR = 2 << 30
_TARGET = FLOOR + (256 << 20)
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
    return dict(host=_host(), mapped=_mapped(pid, weights), file=values['file'],
                mapped_file=values['file_mapped'], writes=values['pswpout'])


def _identity(st):
    return st.st_dev, st.st_ino


def _check_file(path, fd, stamp):
    st = os.fstat(fd)
    require(path.name in ('infer-engine', 'dense.bin') and stat.S_ISREG(st.st_mode) and
            st.st_uid == os.getuid() and st.st_nlink == 1 and path.resolve(strict=True) == path and
            [str(path), *_identity(st), st.st_size, st.st_mtime_ns, st.st_ctime_ns] == stamp and
            os.path.samestat(path.stat(), st), 'loader cache file identity changed')
    return _identity(st)


def _unused(pid, identities):
    proc = Path('/proc', str(pid))
    for entry in (proc/'fd').iterdir():
        try:
            if _identity(entry.stat()) in identities:
                return False
        except FileNotFoundError:
            continue  # The worker closed that descriptor during the check.
    with (proc/'maps').open(errors='replace') as stream:
        for line in stream:
            fields = line.split(None, 5)
            major, minor = (int(x, 16) for x in fields[3].split(':'))
            if (os.makedev(major, minor), int(fields[4])) in identities:
                return False
    return True


def _progress(first, current):
    require(all(b >= a for a, b in zip(first['mapped'], current['mapped'], strict=True)),
            'serving model residency declined during preparation')
    require(first['writes'] == current['writes'] and all(first['host'][k] == current['host'][k]
            for k in ('pswpout', 'oom_kill', 'pgscan_direct', 'pgscan_kswapd')),
            'concurrent host pressure during preparation')
    require(current['host']['available'] >= 16 << 30, 'insufficient host reserve')


def prepare(h, scope, pid, weights, candidates):
    name = h.guard.pidgroup(os.getpid())
    require(scope[0] == name and name.startswith(f'/user.slice/user-{os.getuid()}.slice/') and
            h.guard.pidgroup(pid) != name, 'wrong coordinator or serving group')
    group = h.guard.cgpath(name)
    first = current = _snapshot(group, scope, pid, weights)
    _progress(first, current)
    # A terminal charge can represent pages mapped by another cgroup.
    # Never reclaim the group, or touch either GGUF. Use only old private
    # executable copies and the loader-only dense source, not its RAM copy.
    require([p.name for p, _ in candidates] == ['infer-engine', 'infer-engine', 'dense.bin'] and
            sum(stamp[3] for _, stamp in candidates) <= 1 << 30, 'wrong loader file budget')
    steps = []
    with ExitStack() as stack:
        files = []
        ids = set()
        for path, stamp in candidates:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            stack.callback(os.close, fd)
            ids.add(_check_file(path, fd, stamp))
            files.append((path, fd, stamp))
        require(len(ids) == len(files), 'duplicate loader file')
        for path, fd, stamp in files:
            if current['host']['free'] >= _TARGET:
                break
            require(_unused(pid, ids), 'serving worker has a loader file open or mapped')
            _check_file(path, fd, stamp)
            os.posix_fadvise(fd, 0, stamp[3], os.POSIX_FADV_DONTNEED)
            _check_file(path, fd, stamp)
            current = _snapshot(group, scope, pid, weights)
            _progress(first, current)
            steps.append(dict(requested=stamp[3], after=current))
    require(current['host']['free'] >= FLOOR, 'file-only headroom insufficient')
    return dict(before=first, steps=steps, after=current)
