"""Private diagnostics for native windows. No authorization or timing decisions."""
from itertools import pairwise
from pathlib import Path

import deep256_paging_fences as fences


# Bound the extra work on the host's once-per-second guard thread. Process
# evidence is optional; a busy terminal must not hide a host or cgroup delta.
_MAX_MEMBERS = 64


def _members(group):
    pids = (group/'cgroup.procs').read_bytes().splitlines()
    if len(pids) > _MAX_MEMBERS:
        return None
    result = {}
    for pid in pids:
        proc = Path('/proc', pid.decode())
        stat = proc/'stat'
        before = stat.read_bytes().rpartition(b') ')[2].split()
        status = (proc/'status').read_bytes().splitlines()
        after = stat.read_bytes().rpartition(b') ')[2].split()
        if len(before) < 20 or len(after) < 20 or before[19] != after[19]:
            return None
        swap = [int(line.split()[1]) for line in status if line.startswith(b'VmSwap:')]
        if len(swap) != 1 or not status:
            return None
        role = 'omp' if status[0].split(b':', 1)[-1].strip() == b'omp' else 'other'
        result[f'{int(pid)}:{int(before[19])}'] = [role, swap[0], int(after[9])]
    if set(pids) != set((group/'cgroup.procs').read_bytes().splitlines()):
        return None
    return result


def _scope():
    name = Path('/proc/self/cgroup').read_text().strip().removeprefix('0::')
    if not name.startswith('/user.slice/') or '..' in name.split('/'):
        return None
    inode = fences._identity(name)
    group = fences._group(name)
    pages = fences._pages(group/'memory.stat')
    try:
        members = _members(group)
    except (OSError, ValueError):
        members = None
    if pages is None or fences._identity(name) != inode:
        return None
    return dict(identity=inode, pages=pages, members=members)


def _coincident_task(a, b):
    # Major faults include file-backed reads. Never assign a page count to
    # a PID or assume that a falling VmSwap alone proves physical I/O.
    if not a or not b or a.keys() != b.keys():
        return None
    roles = []
    for key, (role, swap, major) in a.items():
        new_role, new_swap, new_major = b[key]
        if new_role != role or new_major < major:
            return None
        if new_swap < swap and new_major > major:
            roles.append(role)
    return roles[0] if len(roles) == 1 else None


def summarize(rows):
    """Never subtract terminal activity from the authoritative host warning."""
    totals = dict(host=[0, 0], terminal=[0, 0], outside=[0, 0], unknown=[0, 0])
    events = []
    for a, b in pairwise(rows):
        old, new = a['scope'], b['scope']
        delta = [y-x for x, y in zip(a['host'], b['host'], strict=True)]
        if min(delta) < 0 or a['end_ns'] >= b['end_ns'] or a['boot'] != b['boot']:
            raise ValueError('host paging observation reset')
        if not any(delta):
            continue
        known = (old is not None and new is not None and old['identity'] == new['identity'] and
                 a['host'] == a['after'] and b['host'] == b['after'])
        task = None
        if known:
            part = [y-x for x, y in zip(old['pages'], new['pages'], strict=True)]
            known = all(0 <= n <= host for n, host in zip(part, delta, strict=True))
        for i, count in enumerate(delta):
            totals['host'][i] += count
            if known:
                totals['terminal'][i] += part[i]
                totals['outside'][i] += count-part[i]
            else:
                totals['unknown'][i] += count
        if known and part[0]:
            task = _coincident_task(old['members'], new['members'])
        events.append(dict(start_ns=a['end_ns'], end_ns=b['end_ns'], host=delta,
                           terminal=part if known else None, coincident_task=task))
    return dict(page_pairs=totals, events=events)


class Trace:
    def __init__(self):
        self.rows = []

    def observe(self, row):
        # The first fence is the very same vmstat read the policy consumed.
        scope = fences._observe(_scope)
        after = fences._observe(fences._pages, Path('/proc/vmstat'))
        self.rows.append(dict(boot=row['boot'], end_ns=row['end_ns'], host=[row['pswpin'], row['pswpout']],
                              scope=scope, after=after))

    def report(self, paging):
        rows = self.rows
        result = summarize(rows)
        if (len(rows) != paging['samples'] + 1 or rows[0]['end_ns'] != paging['baseline']['end_ns'] or
                rows[-1]['end_ns'] != paging['last']['end_ns'] or
                result['page_pairs']['host'] != [paging['swap_in_pages'], paging['swap_out_pages']]):
            raise ValueError('incomplete host paging trace')
        return dict(schema='native-paging-v1', samples=rows, summary=result)
