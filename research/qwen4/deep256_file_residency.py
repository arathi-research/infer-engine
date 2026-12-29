"""Read-only page-cache census of the stock weight sources, not worker memory."""
from contextlib import ExitStack
import ctypes
from dataclasses import dataclass
from json import JSONDecodeError
import mmap
import os
from pathlib import Path
import stat
import subprocess
import sys
import time

from deep256_panel import need

WARM_PERCENT = 95


def _bindings(plan):
    args = plan['cfg']['args']

    def argument(flag):
        need(args.count(flag) == 1, 'missing or ambiguous weight source argument')
        i = args.index(flag) + 1
        need(i < len(args) and Path(args[i]).is_absolute(), 'invalid weight source argument')
        return Path(args[i])

    # PLE names one specific GGUF shard; its numbered filename does not imply
    # the native path opens its sibling. --pack and --mtp select packed weights.
    paths = [('native', argument('--native')), ('ple', argument('--ple-gguf')),
             ('packed_dense', argument('--pack') / 'dense.bin')]
    if plan['cfg']['mtp']:
        draft = argument('--mtp')
        paths.extend((('draft_dense', draft / 'dense.bin'), ('draft_experts', draft / 'experts.bin')))
    else:
        need('--mtp' not in args, 'unaccounted draft source')
    bindings = []
    for role, path in paths:
        record = plan['inputs'].get(str(path))
        need(isinstance(record, dict) and isinstance(record.get('stamp'), list), 'unbound weight source')
        bindings.append((role, path, record['stamp']))
    return bindings


def _stamp_fields(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def _match(path, expected):
    resolved = path.resolve(strict=True)
    st = resolved.lstat()
    need(stat.S_ISREG(st.st_mode) and st.st_size > 0, 'weight source is not a nonempty regular file')
    need(expected == [str(resolved), *_stamp_fields(st)], 'frozen weight identity changed')
    return resolved, st


def _access(fd, st):
    # Linux may synthesize an all-resident vector for a mapping without these
    # permissions. Do not rely on capabilities or try an actual writable open.
    if st.st_uid == os.getuid():
        return 'owner'
    need(os.access(f'/proc/self/fd/{fd}', os.W_OK, effective_ids=True), 'mincore residency is not verifiable')
    return 'w_ok'


def _proc_fields(path, label):
    with open(path, 'rb') as counters:
        for row in counters:
            key, _, fields = row.partition(b':')
            if key == label:
                return fields.split()
    need(False, 'missing observer process metadata')


def _credentials():
    uids = _proc_fields('/proc/thread-self/status', b'Uid')
    need(len(uids) == 4 and all(uid.isdigit() for uid in uids), 'invalid observer UID metadata')
    need(int(uids[0]) == int(uids[1]) == int(uids[3]) == os.getuid(), 'observer credential mismatch')


def _read_bytes():
    fields = _proc_fields('/proc/self/io', b'read_bytes')
    need(len(fields) == 1 and fields[0].isdigit(), 'invalid observer read_bytes counter')
    return int(fields[0])


class _LinuxMapping:
    def __init__(self):
        libc = ctypes.CDLL(None, use_errno=True)
        ptr, size, integer = ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        self._mmap = libc.mmap
        self._mmap.argtypes = (ptr, size, integer, integer, integer, ctypes.c_long)
        self._mmap.restype = ptr
        self._munmap = libc.munmap
        self._munmap.argtypes = (ptr, size)
        self._munmap.restype = integer
        self.mincore = libc.mincore
        self.mincore.argtypes = (ptr, size, ptr)
        self.mincore.restype = integer

    def _unmap(self, address, size):
        need(self._munmap(address, size) == 0, 'cannot unmap weight source')

    def map(self, stack, fd, size):
        need(size <= ctypes.c_size_t(-1).value, 'weight source exceeds address space')
        # PROT_NONE: no payload dereference is even possible. No MAP_POPULATE,
        # advice, readahead, reads or writes on any file being measured.
        address = self._mmap(None, size, 0, mmap.MAP_PRIVATE, fd, 0)
        need(address != ctypes.c_void_p(-1).value, 'cannot map weight source without access')
        stack.callback(self._unmap, address, size)
        return address


@dataclass
class _Artifact:
    fd: int
    stat: os.stat_result
    access: str
    roles: list[str]


def _open_artifacts(stack, bindings):
    artifacts = {}
    for role, path, expected in bindings:
        resolved, st = _match(path, expected)
        key = (st.st_dev, st.st_ino)
        if key not in artifacts:
            # Pin the inode before opening it read-only so a replacement special
            # file cannot be opened, even if the name changes after the stat.
            pin = os.open(resolved, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW)
            try:
                pinned = os.fstat(pin)
                need(stat.S_ISREG(pinned.st_mode) and _stamp_fields(pinned) == expected[1:],
                     'frozen weight identity changed at open')
                fd = os.open(f'/proc/self/fd/{pin}', os.O_RDONLY | os.O_CLOEXEC)
                stack.callback(os.close, fd)
            finally:
                os.close(pin)
            artifacts[key] = _Artifact(fd, pinned, _access(fd, pinned), [])
        artifacts[key].roles.append(role)
    return list(artifacts.values())


def _summarize(before, after, size, page):
    pages = (size + page - 1) // page
    need(len(before) == len(after) == pages and pages > 0, 'incomplete mincore vectors')
    stable = gained = lost = 0
    for a, b in zip(before, after):
        if a & 1:
            if b & 1:
                stable += 1
            else:
                lost += 1
        elif b & 1:
            gained += 1
    tail = size % page
    sweeps = []
    for vector, resident in ((before, stable + lost), (after, stable + gained)):
        tail_resident = bool(vector[-1] & 1) if tail else None
        resident_bytes = resident * page - ((page - tail) if tail_resident else 0)
        sweeps.append(dict(resident_pages=resident, resident_bytes=resident_bytes, tail_resident=tail_resident,
                           warm=100 * resident_bytes >= WARM_PERCENT * size))
    return dict(file_bytes=size, pages=pages, tail_bytes=tail, sweeps=sweeps,
                stable_resident_pages=stable, stable_nonresident_pages=pages - stable - gained - lost,
                gained_pages=gained, lost_pages=lost, warm=all(row['warm'] for row in sweeps))


def _capture(bindings):
    need(sys.platform == 'linux', 'mincore census requires Linux')
    _credentials()
    need(bindings, 'no weight sources')
    page = os.sysconf('SC_PAGE_SIZE')
    need(page > 0, 'invalid page size')
    linux = _LinuxMapping()
    accounting, reports = [], []
    with ExitStack() as stack:
        artifacts = _open_artifacts(stack, bindings)
        maps = [(linux.map(stack, item.fd, item.stat.st_size), item.stat.st_size) for item in artifacts]
        count = [(size + page - 1) // page for _, size in maps]
        vectors = [[(ctypes.c_ubyte * n)() for n in count] for _ in range(2)]
        for sweep in vectors:
            # Count only the observer process during each sweep, excluding
            # authentication, mapping, result processing and serving checks.
            start_bytes = _read_bytes()
            start_ns = time.monotonic_ns()
            for (address, size), vector in zip(maps, sweep):
                need(linux.mincore(address, size, vector) == 0, 'mincore sweep failed')
            end_ns = time.monotonic_ns()
            delta = _read_bytes() - start_bytes
            need(delta == 0, 'observer storage read or counter rollback during mincore')
            accounting.append(dict(read_bytes_delta=delta, elapsed_ns=end_ns - start_ns))
        _credentials()
        for _, path, stamp in bindings:
            _match(path, stamp)
        for item, first, second in zip(artifacts, *vectors):
            st = os.fstat(item.fd)
            need(_stamp_fields(st) == _stamp_fields(item.stat), 'mapped weight identity changed during capture')
            need(_access(item.fd, st) == item.access, 'mincore access changed during capture')
            reports.append(dict(_summarize(first, second, st.st_size, page), roles=item.roles,
                                access=item.access, mincore_verifiable=True))
    return dict(artifacts=reports, screen=all(row['warm'] for row in reports),
                capture=dict(page_size_bytes=page, unique_files=len(reports), roles=len(bindings),
                             pages_per_sweep=sum(count), sweeps=accounting,
                             io_scope='observer_process', mapping='private_prot_none', bytes_scope='logical_file'),
                warm_min_percent=WARM_PERCENT, frozen_stamps_match=True,
                not_measured=['worker_charge', 'pinned_ram', 'reclaimability'])


def _serving(plan):
    import deep256_host as h
    from deep256_campaign_profile import Profile

    try:
        row, owner = h._selected_worker()
        worker = h.attest(row, plan['cfg'], plan['binary'], profile=Profile.SOLO)
        h.same_owner(h.rt.unit_info(h.rt.LOCAL_UNIT), owner)
        return owner, worker['pid'], h.rt.identity(worker['pid']), h._router_owner()
    except (h.Blocked, h.guard.GuardError, OSError, subprocess.SubprocessError):
        need(False, 'cannot attest current stock serving ownership')


def study(source: Path):
    """Use a separate observer process; make no request that runs inference."""
    import deep256_arena_stop as stop
    import deep256_campaign_guard as guard
    from deep256_campaign_handoff import _Evidence

    need(isinstance(source, Path), 'invalid source path')
    try:
        source_proof = stop.read(source)[0]
        plan = _Evidence(source).sealed('plan.json')
    except (OSError, RuntimeError, JSONDecodeError):
        need(False, 'cannot authenticate stopped arena evidence')
    need(guard.digest(plan) == source_proof['plan_sha256'] == stop.PLAN, 'frozen plan changed')
    bindings = _bindings(plan)
    before = _serving(plan)
    try:
        captured = _capture(bindings)
    except OSError:
        need(False, 'cannot verify weight residency')
    need(before == _serving(plan), 'serving ownership changed during capture')
    return dict(captured, serving_ownership_unchanged=True,
                source={key: source_proof[key] for key in ('plan_sha256', 'journal_sha256', 'evidence_sha256')})
