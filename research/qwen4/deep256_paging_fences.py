"""Passive cgroup-v2 calibration. No service discovery, policy or admission authority."""
from collections import Counter
import hashlib
from itertools import pairwise
import json
import os
from pathlib import Path, PurePosixPath
import re
import time

from deep256_panel import _json, digest, need


_SECOND = 1_000_000_000
_SECONDS = 60
_CG = Path('/sys/fs/cgroup')
_PROC = Path('/proc')
_BOOT = re.compile(r'[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}')
_APP = r'/user\.slice/user-([0-9]+)\.slice/user@\1\.service/app\.slice/'
_STOCK = re.compile(_APP + r'picker-local\.service')
_TRIAL = re.compile(_APP + r'deep256-[0-9a-f]{20}\.service')


def _observe(read, *args):
    try:
        return read(*args)
    except (OSError, UnicodeError):
        return None


def _pages(path):
    values = {}
    for line in path.read_bytes().splitlines():
        key, _, raw = line.partition(b' ')
        if key in (b'pswpin', b'pswpout'):
            if key in values or not raw.isdigit() or len(raw) > 20:
                return None
            values[key] = int(raw)
    if len(values) == 2:
        return [values[b'pswpin'], values[b'pswpout']]


def _boot():
    boot = (_PROC/'sys/kernel/random/boot_id').read_text().strip()
    return boot if _BOOT.fullmatch(boot) else None


def _parents(worker):
    return tuple(map(str, reversed(PurePosixPath(worker).parents)))


def _group(name):
    return _CG / name[1:]


def _children(parent):
    names = set()
    with os.scandir(_group(parent)) as entries:
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                if not entry.name.isprintable():
                    return None
                names.add(parent.rstrip('/') + '/' + entry.name)
    return names


def _identity(name):
    st = _group(name).stat()
    return [st.st_dev, st.st_ino]


def _members(worker):
    members = []
    for pid in (_group(worker)/'cgroup.procs').read_bytes().splitlines():
        if not pid.isdigit():
            return None
        proc = _PROC / pid.decode()
        fields = (proc/'stat').read_bytes().rpartition(b') ')[2].split()
        if (len(fields) < 20 or fields[0] in (b'Z', b'X', b'x') or not fields[19].isdigit()
                or '0::' + worker not in (proc/'cgroup').read_text().splitlines()):
            return None
        members.append([int(pid), int(fields[19])])  # PID and start ticks, never process names.
    if members and len({p for p, _ in members}) == len(members):
        return sorted(members)


def _inventory(worker):
    names = {'/'}
    listed = True
    for parent, child in pairwise((*_parents(worker), worker)):
        children = _observe(_children, parent)
        if not children or child not in children:
            listed = False
        names.update(children or ())
        names.add(child)  # Keep the binding even if a sibling cannot be enumerated.
    return dict(listed=listed, groups={n: _observe(_identity, n) for n in sorted(names)},
                members=_observe(_members, worker))


def _now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)  # Monotonic, including suspend.


def sample(unit='picker-local.service'):
    """One private phase boundary. All page pairs are [pswpin, pswpout], IDs [dev, ino]."""
    need(isinstance(unit, str) and re.fullmatch(r'[A-Za-z0-9@_.-]+\.service', unit), 'invalid worker unit')
    uid = os.getuid()
    worker = f'/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{unit}'
    start = _now()
    boot = _observe(_boot)
    vm = _observe(_pages, _PROC/'vmstat')
    before = _inventory(worker)
    before.update(boot=boot, vmstat_pages=vm)
    pages = {n: _observe(_pages, _group(n)/'memory.stat') for n in before['groups']}
    after = _inventory(worker)
    after.update(vmstat_pages=_observe(_pages, _PROC/'vmstat'), boot=_observe(_boot))
    return dict(start_ns=start, end_ns=_now(), worker=worker, before=before, after=after,
                memory_stat_pages=pages)


def capture(destination: Path):
    """Reserve a new private file before spending the single 60-second observation."""
    fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w', encoding='ascii') as out:
        rows = [sample()]
        anchor = rows[0]['end_ns']
        for i in range(1, _SECONDS + 1):
            left = anchor + i * _SECOND - _now()
            if left > 0:
                time.sleep(left / _SECOND)
            rows.append(sample())
        json.dump(dict(schema='paging-fences-v1', samples=rows, sha256=digest(rows)), out,
                  sort_keys=True, allow_nan=False, separators=(',', ':'))
        out.write('\n')
        out.flush()
        os.fchmod(fd, 0o400)


def _uint(n):
    return type(n) is int and 0 <= n < 1 << 64


def _pair(value):
    return isinstance(value, list) and len(value) == 2 and all(map(_uint, value))


def _validate(row, *, trial_group=None):
    need(isinstance(row, dict) and row.keys() == {'start_ns', 'end_ns', 'worker', 'before', 'after',
         'memory_stat_pages'} and _uint(row['start_ns']) and _uint(row['end_ns'])
         and isinstance(row['worker'], str), 'invalid paging boundary')
    worker = row['worker']
    if trial_group is None:
        need(_STOCK.fullmatch(worker), 'invalid stock worker target')
    else:
        need(worker == trial_group and _TRIAL.fullmatch(worker), 'invalid bound trial target')
    parents = _parents(worker)
    for edge in (row['before'], row['after']):
        need(isinstance(edge, dict) and edge.keys() == {'boot', 'vmstat_pages', 'groups', 'listed', 'members'}
             and type(edge['listed']) is bool and (edge['boot'] is None or isinstance(edge['boot'], str)
             and _BOOT.fullmatch(edge['boot'])) and (edge['vmstat_pages'] is None or _pair(edge['vmstat_pages'])),
             'invalid paging fence')
        members = edge['members']
        need(members is None or isinstance(members, list) and members and all(_pair(m) and m[0] > 0 for m in members)
             and members == sorted(members) and len({m[0] for m in members}) == len(members), 'invalid process binding')
        groups = edge['groups']
        need(isinstance(groups, dict) and set(parents).union({worker}) <= groups.keys(), 'missing hierarchy')
        for name, identity in groups.items():
            parent, _, child = name.rpartition('/')
            need(name == '/' or (parent or '/') in parents and child not in ('', '.', '..') and name.startswith('/')
                 and not name.startswith('//') and child.isprintable(), 'overlapping or invalid cgroup cut')
            need(identity is None or _pair(identity) and identity[1] > 0, 'invalid group binding')
    pages = row['memory_stat_pages']
    need(isinstance(pages, dict) and pages.keys() == row['before']['groups'].keys()
         and all(p is None or _pair(p) for p in pages.values()), 'invalid counter roster')


def _delta(a, b):
    return b[0] - a[0], b[1] - a[1]


def _partition(worker, changes, host):
    # Check each cut separately. Only the frontier (never its ancestors) counts as contributors.
    sums = {p: [0, 0] for p in _parents(worker)}
    contributors = 0
    for name, (reads, writes) in changes.items():
        if name != '/':
            pair = sums[name.rpartition('/')[0] or '/']
            pair[0] += reads
            pair[1] += writes
            contributors += name not in sums and bool(reads or writes)
    if changes['/'] == host and all(changes[p] == tuple(total) for p, total in sums.items()):
        return contributors


def _binding(edge, worker):
    root, group = edge['groups']['/'], edge['groups'][worker]
    if (edge['boot'] and edge['members'] and root and group
            and root[0] == group[0] and root != group):
        return edge['boot'], root, worker, group, edge['members']


def _analyze(rows):
    anchor = rows[0]['end_ns']
    slots = [0 < anchor - rows[0]['start_ns'] < _SECOND]
    for i, row in enumerate(rows[1:], 1):
        due = anchor + i * _SECOND
        slots.append(due <= row['start_ns'] < row['end_ns'] < due + _SECOND)
    fences = [(edge, row['worker']) for row in rows for edge in (row['before'], row['after'])]
    first = _binding(*fences[0])
    stable = first is not None and all(_binding(*f) == first for f in fences)
    # Include in-scan and terminal movement, even when a reset or read failure precludes attribution.
    observed = [0, 0]
    for ((a, _), (b, _)) in pairwise(fences):
        if a['boot'] and a['boot'] == b['boot'] and a['vmstat_pages'] and b['vmstat_pages']:
            for k, n in enumerate(_delta(a['vmstat_pages'], b['vmstat_pages'])):
                observed[k] += max(n, 0)

    issues = Counter()
    covered = resolved = positive = contributors = 0
    group_change = False
    for i, (a, b) in enumerate(pairwise(rows)):
        flags = set()
        edges = fences[2*i:2*i+4]
        vm = [e['vmstat_pages'] for e, _ in edges]
        if not (slots[i] and slots[i+1]):
            flags.add('gap')
        if any(e['boot'] is None or e['boot'] != edges[0][0]['boot'] for e, _ in edges):
            flags.add('boot')
        if None in vm:
            flags.add('missing_global')
        elif any(min(_delta(x, y)) < 0 for x, y in pairwise(vm)):
            flags.add('global_reset')
        covered += not flags
        if vm[0] != vm[1] or vm[2] != vm[3]:
            flags.add('skew')
        binding = _binding(*edges[0])
        if binding is None or any(_binding(*e) != binding for e in edges):
            flags.add('identity')
        groups = a['before']['groups']
        if any(e['groups'] != groups for e, _ in edges):
            flags.add('churn')
        if any(not e['listed'] or None in e['groups'].values() for e, _ in edges):
            flags.add('missing_group')
        elif len({tuple(v) for v in groups.values()}) != len(groups):
            flags.add('overlap')
        elif any(v[0] != groups['/'][0] for v in groups.values()):
            flags.add('foreign_mount')
        left, right = a['memory_stat_pages'], b['memory_stat_pages']
        if None in left.values() or None in right.values():
            flags.add('missing_counter')
        changes = {n: _delta(left[n], right[n]) for n in left.keys() & right.keys()
                   if left[n] is not None and right[n] is not None
                   and groups[n] is not None and groups[n] == b['before']['groups'][n]}
        group_change |= any(any(d) for d in changes.values())
        if any(min(d) < 0 for d in changes.values()):
            flags.add('group_reset')
        if not flags:
            n = _partition(a['worker'], changes, _delta(vm[1], vm[2]))
            if n is None:
                flags.add('unattributed')
            else:
                resolved += 1
                positive += n > 0
                contributors += n
        issues.update(flags)
    complete = covered == _SECONDS
    return dict(samples=len(rows), global_coverage=complete, identity_stable=stable,
                aggregate_only=dict(covered_intervals=covered, observed_pswpin_pages=observed[0],
                                    observed_pswpout_pages=observed[1]),
                per_sibling=dict(reconciled_intervals=resolved, unknown_intervals=_SECONDS-resolved,
                                 positive_intervals=positive, contributor_intervals=contributors),
                unknown_causes=dict(issues), quiet_preflight=complete and stable and not any(observed) and not group_change,
                screen=resolved == _SECONDS and positive > 0)


def study(source: Path) -> dict:
    raw = source.read_bytes()
    data = _json(raw)
    need(isinstance(data, dict) and data.keys() == {'schema', 'samples', 'sha256'}
         and data['schema'] == 'paging-fences-v1' and isinstance(data['samples'], list)
         and len(data['samples']) == _SECONDS + 1, 'incomplete paging baseline')
    rows = data['samples']
    for row in rows:
        _validate(row)
    need(data['sha256'] == digest(rows), 'paging evidence changed')
    return dict(_analyze(rows), source_sha256=hashlib.sha256(raw).hexdigest())
