"""Portable loopback ownership check and Nano slot-lifetime evidence."""
import re
from deep256_campaign_profile import Profile


def check(text, owned=None, *, profile=None):
    """Every connected server socket must match a distinct owned source port."""
    if owned is None:
        ports = ()
    elif type(owned) is int:
        ports = (owned,)
    elif type(owned) is frozenset and 1 <= len(owned) <= (4 if profile is Profile.QUAD else 2):
        ports = owned
    else:
        raise RuntimeError('invalid client ownership')
    if any(type(port) is not int or not 1 <= port <= 65535 for port in ports):
        raise RuntimeError('invalid client port')
    if not text:
        return
    peers = {f'127.0.0.1:{port}' for port in ports}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 5:
            raise RuntimeError('incomplete client inventory')
        if fields[3] != '127.0.0.1:8080' or fields[4] not in peers:
            raise RuntimeError(f'foreign client: {fields[0]} on port {fields[3].rsplit(":", 1)[-1]}')
        peers.remove(fields[4])


_LIFECYCLE = re.compile(r'launch_slot_|\bslot\s+release\b|stop processing: n_tokens')
_EVENT = re.compile(
    r'\s*(\d{1,9})\.([0-5]\d)\.(\d{3})\.(\d{3})\s+I\s+slot\s+'
    r'(launch_slot_|release):\s+id\s+(\d{1,10})\s*\|\s*task\s+(\d{1,10})\s*\|\s*'
    r'(processing task, is_child = [01]|stop processing: n_tokens = \d+, truncated = [01])\s*',
    re.ASCII)


def _unknown():
    return dict(complete=False, peak_active=0, overlap_s=0.0, tasks=[], pairs=[], kernel_overlap=None)


def occupancy(text):
    """Measure concurrent slot activity, not simultaneous kernel execution.

    Use half-open launch/release intervals. Count wall time with at least two
    active slots once, even when multiple task pairs intersect. A missing or
    inconsistent event invalidates the whole observation, not just its tail.
    """
    active = {}
    tasks = {}
    pairs = []
    last = peak = overlap = 0
    for line in text.splitlines():
        if not _LIFECYCLE.search(line):
            continue
        event = _EVENT.fullmatch(line)
        if not event:
            return _unknown()
        minute, second, ms, us, action, slot, task, detail = event.groups()
        stamp = ((int(minute) * 60 + int(second)) * 1000 + int(ms)) * 1000 + int(us)
        launch = action == 'launch_slot_'
        if stamp < last or launch != detail.startswith('processing task'):
            return _unknown()
        if stamp > last:
            peak = max(peak, len(active))
            if len(active) >= 2:
                overlap += stamp - last
        last = stamp
        slot, task = int(slot), int(task)
        if launch:
            if slot in active or task in tasks:
                return _unknown()
            active[slot] = (task, stamp)
            tasks[task] = dict(slot=slot, task=task)
        else:
            if slot not in active:
                return _unknown()
            current, start = active.pop(slot)
            if current != task or stamp <= start:
                return _unknown()
            tasks[task]['elapsed_s'] = (stamp - start) / 1_000_000
            # Each pair closes exactly once, at the earlier release.
            for other, since in active.values():
                common = stamp - max(start, since)
                if common > 0:
                    pairs.append(dict(tasks=sorted((task, other)), overlap_s=common / 1_000_000))
    if active or not tasks:
        return _unknown()
    return dict(complete=True, peak_active=peak, overlap_s=overlap / 1_000_000,
                tasks=list(tasks.values()), pairs=pairs, kernel_overlap=None)
