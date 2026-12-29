"""One read-ahead extent, outside the two live GGUF resident sets."""
from contextlib import ExitStack
import ctypes
import hashlib
import os
from pathlib import Path
import re
import sys

import deep256_file_residency as files
from deep256_campaign_guard import require
import native_headroom as pressure


_PAGE = 4096
_ALIGN = 2 << 20
_MARGIN = _ALIGN // _PAGE
_CAP = 2 << 30
_TARGET = (3 << 30) + (512 << 20)
_CACHE = bytes(n & 1 for n in range(256))
# Only the high byte is used. Even an absent PTE can be a guard, a swap
# entry or a special mapping. Only a zero status byte is eligible.
_PRESENT = bytes(n >> 7 for n in range(256))
_HOLE = re.compile(rb'\x00{1536,}')
_CACHED = re.compile(rb'\x01{512,}')


def _mapping(proc, artifact):
    st = artifact.stat
    matches = []
    with (proc/'maps').open(errors='replace') as stream:
        for line in stream:
            span, flags, offset, device, inode, *_ = line.split(None, 5)
            if int(inode) != st.st_ino:
                continue
            major, minor = (int(s, 16) for s in device.split(':'))
            if os.makedev(major, minor) == st.st_dev:
                start, end = (int(s, 16) for s in span.split('-'))
                matches.append((start, end, flags, int(offset, 16)))
    require(len(matches) == 1, 'ambiguous weight VMA')
    start, end, flags, offset = matches[0]
    require(flags in ('r--s', 'r--p') and offset == 0 and start % _PAGE == 0 and
            end-start == (st.st_size+_PAGE-1)//_PAGE*_PAGE, 'unbound weight mapping')
    return start, (end-start)//_PAGE


def _status(fd, mapping):
    start, pages = mapping
    result = bytearray(pages)
    for first in range(0, pages, 131072):
        n = min(pages-first, 131072)
        raw = os.pread(fd, n*8, (start//_PAGE+first)*8)
        require(len(raw) == n*8, 'incomplete weight page observation')
        result[first:first+n] = raw[7::8]
    require(result.translate(_PRESENT).count(1) > 0, 'no present model pages')
    return result


def _extent(status, cache, size, free):
    """Use at most one aligned, fully cached hole, with a large edge buffer."""
    require(len(status) == len(cache) == (size+_PAGE-1)//_PAGE, 'incomplete page inventory')
    budget = min(_CAP, max(0, _TARGET-free)) // _ALIGN * _MARGIN
    if not budget:
        return None
    best = None
    # Exclude the partial final page, special entries and nonresident cache.
    for hole in _HOLE.finditer(status):
        start = (hole.start()+2*_MARGIN-1)//_MARGIN*_MARGIN
        end = min(hole.end()-_MARGIN, size//_PAGE)
        for span in _CACHED.finditer(cache, start, end):
            lo = (span.start()+_MARGIN-1)//_MARGIN*_MARGIN
            pages = min(budget, span.end()//_MARGIN*_MARGIN-lo)
            if pages > 0 and (best is None or pages > best[1]):
                best = (lo, pages)
                if pages == budget:
                    return best
    return best


def _retained(before, after):
    present = before.translate(_PRESENT)
    require(len(before) == len(after) and present == after.translate(_PRESENT), 'weight page set changed')
    return dict(pages=present.count(1), sha256=hashlib.sha256(present).hexdigest())


def prepare(h, scope, pid, plan):
    require(sys.platform == 'linux' and sys.byteorder == 'little' and os.sysconf('SC_PAGE_SIZE') == _PAGE,
            'unsupported page-table ABI')
    require(h.guard.pidgroup(os.getpid()) == scope[0] != h.guard.pidgroup(pid), 'wrong coordinator')
    group = h.guard.cgpath(scope[0])
    proc = Path('/proc', str(pid))
    identity = h.rt.identity(pid)
    paths = (plan['argv'][3], plan['argv'][5])
    bindings = [(role, Path(path), plan['inputs'][path]['stamp'])
                for role, path in zip(('native', 'ple'), paths, strict=True)]
    files._credentials()
    linux = files._LinuxMapping()
    initial = pressure._snapshot(group, scope, pid, paths)
    pressure._progress(initial, initial)
    with ExitStack() as stack:
        artifacts = files._open_artifacts(stack, bindings)
        require([a.roles for a in artifacts] == [['native'], ['ple']], 'aliased weight artifacts')
        trunk = artifacts[0]
        size = trunk.stat.st_size
        address = linux.map(stack, trunk.fd, size)
        mappings = [_mapping(proc, a) for a in artifacts]
        pm = stack.enter_context((proc/'pagemap').open('rb', buffering=0))
        vector = (ctypes.c_ubyte*mappings[0][1])()

        def scan():
            require(h.rt.identity(pid) == identity and [_mapping(proc, a) for a in artifacts] == mappings,
                    'worker or weight mapping changed')
            for _, path, stamp in bindings:
                files._match(path, stamp)
            require(linux.mincore(address, size, vector) == 0, 'weight cache inventory failed')
            return bytes(vector).translate(_CACHE), [_status(pm.fileno(), m) for m in mappings]

        cached, first = scan()
        selected = _extent(first[0], cached, size, initial['host']['free'])
        if selected is None:
            require(initial['host']['free'] >= pressure.FLOOR, 'no eligible read-ahead extent')
        before, second = scan()
        for a, b in zip(first, second, strict=True):
            _retained(a, b)
        lo, count = selected or (0, 0)
        if count:
            require(second[0].count(0, lo, lo+count) == count and before.count(1, lo, lo+count) == count,
                    'selected range is no longer unused cached data')
            os.posix_fadvise(trunk.fd, lo*_PAGE, count*_PAGE, os.POSIX_FADV_DONTNEED)
        after, last = scan()
        live = [_retained(a, b) for a, b in zip(first, last, strict=True)]
        released = count-after.count(1, lo, lo+count)
        require(not count or released > 0, 'read-ahead advice did not free cache')
    current = pressure._snapshot(group, scope, pid, paths)
    pressure._progress(initial, current)
    require(current['host']['free'] >= pressure.FLOOR, 'insufficient file-cache reserve')
    return dict(before=initial, after=current, live=live, offset_pages=lo, advised_pages=count,
                released_pages=released, page_bytes=_PAGE)
