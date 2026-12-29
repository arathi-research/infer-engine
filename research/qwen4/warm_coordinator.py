#!/usr/bin/env python3
"""One-shot MADV_WILLNEED for an identified coordinator. No memory contents or signals."""
import argparse
import ctypes
import json
import mmap
import os
from pathlib import Path
import stat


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


def _target(proc):
    fields = (proc/'stat').read_bytes().rpartition(b') ')[2].split()
    exe = (proc/'exe').stat()
    group = (proc/'cgroup').read_text().strip().removeprefix('0::')
    if (not group.startswith(f'/user.slice/user-{os.getuid()}.slice/') or '..' in group.split('/') or
            (proc/'comm').read_text().strip() != 'omp' or proc.stat().st_uid != os.getuid()):
        raise ValueError('not an owned coordinator')
    scope = Path('/sys/fs/cgroup')/group[1:]
    if (scope/'memory.swap.max').read_text().strip() != '0':
        raise ValueError('coordinator swap prevention is not active')
    return dict(pid=int(proc.name), start=int(fields[19]), uid=os.getuid(), exe_inode=exe.st_ino,
                exe_dev=exe.st_dev, group_inode=scope.stat().st_ino,
                boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip())


def _advise(fd, regions):
    # The kernel walks swapped PTEs; no userspace copy, ptrace attach or eviction.
    iov = (_IOVec * len(regions))(*(_IOVec(addr, length) for addr, length, _ in regions))
    call = ctypes.CDLL(None, use_errno=True).process_madvise
    call.argtypes = [ctypes.c_int, ctypes.POINTER(_IOVec), ctypes.c_size_t, ctypes.c_int, ctypes.c_uint]
    call.restype = ctypes.c_ssize_t
    result = call(fd, iov, len(iov), mmap.MADV_WILLNEED, 0)
    if result < 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    if result != sum(length for _, length, _ in regions):
        raise RuntimeError('partial prefetch advice; not retrying changed mappings')
    return result


def warm(witness, *, apply=False):
    if os.getuid() == 0 or os.getuid() != os.geteuid():
        raise ValueError('run as the coordinator user, not as root')
    st = witness.lstat()
    if (st.st_uid != os.getuid() or not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o400
            or st.st_nlink != 1 or not 0 < st.st_size <= 1024):
        raise ValueError('unsafe process witness')
    bound = json.loads(witness.read_bytes())
    pid = bound['pid']
    if type(pid) is not int or pid <= 1:
        raise ValueError('invalid coordinator PID')
    proc = Path('/proc')/str(pid)
    fd = os.pidfd_open(pid)
    try:
        if _target(proc) != bound:
            raise ValueError('coordinator generation changed')
        with (proc/'smaps').open(encoding='ascii', errors='replace') as stream:
            regions = list(_ranges(stream))
        swapped = sum(n for _, _, n in regions)
        available = int(next(line for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:')).split()[1])
        if (len(regions) > os.sysconf('SC_IOV_MAX') or swapped > 256*1024 or available < 16*1024**2
                or sum(length for _, length, _ in regions) > 16 << 30 or _target(proc) != bound):
            raise ValueError('prefetch budget or coordinator binding failed')
        if apply and regions:
            _advise(fd, regions)
        return dict(eligible_swap_kib=swapped, mappings=len(regions), advice_submitted=apply and bool(regions))
    finally:
        os.close(fd)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('witness', type=Path)
    parser.add_argument('--apply', action='store_true', help='requires CAP_SYS_NICE; never run inside a measurement')
    args = parser.parse_args()
    print(json.dumps(warm(args.witness, apply=args.apply)))
