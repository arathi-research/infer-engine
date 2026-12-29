#!/usr/bin/env python3
"""One-shot MADV_WILLNEED for identified coordinators. No memory contents or signals."""
import argparse
from contextlib import ExitStack
import ctypes
import json
import mmap
import os
from pathlib import Path
import stat
import struct


_PAGE = os.sysconf('SC_PAGE_SIZE')
_MAX_ADVICE = 256 << 20  # Across all targets, well below Linux MAX_RW_COUNT.


class _IOVec(ctypes.Structure):
    _fields_ = [('base', ctypes.c_void_p), ('length', ctypes.c_size_t)]


def _ranges(lines):
    """Only readable, writable private anonymous mappings with existing swap entries."""
    region = None
    for line in lines:
        fields = line.split(None, 5)
        if len(fields) >= 5 and '-' in fields[0]:
            region = None
            if fields[1:5] == ['rw-p', '00000000', '00:00', '0'] and (
                    len(fields) == 5 or fields[5].strip() in ('[heap]', '[stack]') or fields[5].startswith('[anon:')):
                start, end = (int(x, 16) for x in fields[0].split('-'))
                region = (start, end-start)
        elif region is not None and line.startswith('Swap:'):
            if fields[2] != 'kB' or not 0 <= int(fields[1]) * 1024 <= region[1]:
                raise ValueError('invalid mapping swap size')
            if int(fields[1]):
                yield (*region, int(fields[1]))
            region = None


def _swapped(fd, mappings):
    # Inspect pagemap flags only. Guard markers can have bit 62 set as well.
    # Never submit the entire VMA: a sparse reservation can exceed 4 GiB.
    for start, length, _ in mappings:
        run = None
        for base in range(start, start+length, 8192*_PAGE):
            size = min(8192, (start+length-base)//_PAGE)*8
            flags = os.pread(fd, size, base//_PAGE*8)
            if len(flags) != size:
                raise ValueError('incomplete page map')
            for i, (entry,) in enumerate(struct.iter_unpack('=Q', flags)):
                addr = base+i*_PAGE
                if entry >> 62 == 1 and not entry & (1 << 58):
                    if run is None:
                        run = addr
                elif run is not None:
                    yield run, addr-run
                    run = None
        if run is not None:
            yield run, start+length-run


def _scope(proc):
    group = (proc/'cgroup').read_text().strip().removeprefix('0::')
    if not group.startswith(f'/user.slice/user-{os.getuid()}.slice/') or '..' in group.split('/'):
        raise ValueError('not an owned user scope')
    scope = Path('/sys/fs/cgroup')/group[1:]
    if (scope/'memory.swap.max').read_text().strip() != '0':
        raise ValueError('coordinator swap prevention is not active')
    return scope


def _target(proc):
    fields = (proc/'stat').read_bytes().rpartition(b') ')[2].split()
    exe = (proc/'exe').stat()
    if (proc/'comm').read_text().strip() != 'omp' or proc.stat().st_uid != os.getuid():
        raise ValueError('not an owned coordinator')
    return dict(pid=int(proc.name), start=int(fields[19]), uid=os.getuid(), exe_inode=exe.st_ino,
                exe_dev=exe.st_dev, group_inode=_scope(proc).stat().st_ino,
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def _usage(scope):
    charge = int((scope/'memory.swap.current').read_text())
    cached = int(dict(line.split() for line in (scope/'memory.stat').read_text().splitlines())['swapcached'])
    return dict(swap_bytes=charge, swapcached_bytes=cached, uncached_estimate_bytes=max(0, charge-cached))


def _advise(fd, regions):
    call = ctypes.CDLL(None, use_errno=True).process_madvise
    call.argtypes = [ctypes.c_int, ctypes.POINTER(_IOVec), ctypes.c_size_t, ctypes.c_int, ctypes.c_uint]
    call.restype = ctypes.c_ssize_t
    limit = os.sysconf('SC_IOV_MAX')
    for offset in range(0, len(regions), limit):
        batch = regions[offset:offset+limit]
        iov = (_IOVec * len(batch))(*(_IOVec(addr, length) for addr, length in batch))
        result = call(fd, iov, len(batch), mmap.MADV_WILLNEED, 0)
        if result < 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        if result != sum(length for _, length in batch):
            raise RuntimeError('partial prefetch advice; not retrying changed mappings')


def warm(witness, *, apply=False):
    if os.getuid() == 0 or os.getuid() != os.geteuid():
        raise ValueError('run as the coordinator user, not as root')
    with os.fdopen(os.open(witness, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
        st = os.fstat(stream.fileno())
        if (st.st_uid != os.getuid() or not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o400
                or st.st_nlink != 1 or not 0 < st.st_size <= 1024):
            raise ValueError('unsafe process witness')
        owners = json.load(stream)
    if not isinstance(owners, list) or not 1 <= len(owners) <= 2:
        raise ValueError('expected one or two coordinator generations')
    targets = {}
    eligible = 0
    with ExitStack() as stack:
        for bound in owners:
            pid = bound['pid']
            if type(pid) is not int or pid <= 1 or pid in targets:
                raise ValueError('invalid or duplicate coordinator PID')
            proc = Path('/proc')/str(pid)
            fd = os.pidfd_open(pid)
            stack.callback(os.close, fd)
            if _target(proc) != bound or bound['group_inode'] != owners[0]['group_inode']:
                raise ValueError('coordinator generation changed')
            with (proc/'smaps').open(encoding='ascii', errors='replace') as stream:
                mappings = list(_ranges(stream))
            if sum(n for _, n, _ in mappings) > 16 << 30:
                raise ValueError('mapping scan budget exceeded')
            with (proc/'pagemap').open('rb', buffering=0) as stream:
                regions = []
                for addr, length in _swapped(stream.fileno(), mappings):
                    eligible += length
                    if eligible > _MAX_ADVICE:
                        raise ValueError('prefetch budget exceeded')
                    regions.append((addr, length))
            targets[pid] = proc, fd, regions
        scope = _scope(targets[owners[0]['pid']][0])
        before = _usage(scope)
        available = int(next(line for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')).split()[1])
        if available < 16*1024**2 or any(_target(targets[b['pid']][0]) != b for b in owners):
            raise ValueError('prefetch headroom or coordinator binding failed')
        if apply:
            for bound in owners:
                proc, fd, regions = targets[bound['pid']]
                if _target(proc) != bound:
                    raise ValueError('coordinator generation changed before advice')
                if regions:
                    _advise(fd, regions)
        # WILLNEED is asynchronous. A later preview can show the scope trend;
        # neither syscall acceptance nor VmSwap proves completion.
        return dict(targets=len(targets), eligible_swap_kib=eligible//1024, before=before,
                    advice_submitted=apply and bool(eligible), after=_usage(scope))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('witness', type=Path)
    parser.add_argument('--apply', action='store_true', help='requires CAP_SYS_NICE; never run inside a measurement')
    args = parser.parse_args()
    print(json.dumps(warm(args.witness, apply=args.apply)))
