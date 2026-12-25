"""Bounded host paging for the retained SC4 picker only."""
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import time

POLICY_ID = 'sc4-picker-paging-v2'
POLICY_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
SECOND = 1_000_000_000
MAX_GAP = 5 * SECOND
COUNTERS = ('pswpin', 'pswpout', 'oom_kill')


def need(ok, code):
    if not ok:
        raise RuntimeError(code)


def valid(row):
    return isinstance(row, dict) and isinstance(row.get('boot'), str) and bool(row['boot']) and all(type(row.get(k)) is int and row[k] >= 0 for k in (*COUNTERS, 'end_ns'))


class Paging:
    """One sample per complete interval, never one sample per attribution node."""
    def __init__(self, page_size, baseline_dict, *, max_gap_ns=MAX_GAP):
        need(valid(baseline_dict), 'invalid_baseline')
        need(type(page_size) is int and page_size > 0 and 0 < max_gap_ns <= MAX_GAP, 'invalid_sampling_parameters')
        self.base = self.prev = baseline_dict.copy()
        self.size = page_size
        self.gap = max_gap_ns
        self.window = deque()
        self.rolling = self.sustained = self.peak = self.peak_interval = 0

    def observe(self, row):
        need(valid(row), 'invalid_observation')
        need(row['boot'] == self.base['boot'], 'boot_changed')
        dt = row['end_ns'] - self.prev['end_ns']
        need(dt > 0, 'invalid_timestamp')
        need(all(row[k] >= self.prev[k] for k in COUNTERS), 'host_counter_reset')
        errors = []
        if dt >= self.gap: errors.append('sampling_gap')
        if row['oom_kill'] > self.base['oom_kill']: errors.append('host_oom_kill')
        di, do = (row[k] - self.prev[k] for k in COUNTERS[:2])
        n = (di + do) * self.size
        self.sustained = self.sustained + dt if n * SECOND >= (4 << 20) * dt else 0
        while self.window and self.window[0][0] <= row['end_ns'] - 60 * SECOND:
            self.rolling -= self.window.popleft()[1]
        if n:
            self.window.append((row['end_ns'], n))
            self.rolling += n
        self.peak = max(self.peak, self.rolling)
        self.peak_interval = max(self.peak_interval, n)
        if self.sustained >= 30 * SECOND: errors.append('sustained_paging')
        if self.rolling >= 1 << 30: errors.append('burst_paging')
        self.prev = row.copy()
        return dict(violations=errors, warning=bool(n), end_ns=row['end_ns'], elapsed_ns=dt,
                    delta_pswpin=di, delta_pswpout=do, interval_bytes=n, sustained_ns=self.sustained,
                    rolling_bytes=self.rolling, peak_window_bytes=self.peak, peak_interval_bytes=self.peak_interval,
                    swap_in_pages=row['pswpin']-self.base['pswpin'], swap_out_pages=row['pswpout']-self.base['pswpout'])


def start_ticks(pid):
    stat = Path('/proc', str(pid), 'stat').read_bytes().rsplit(b')', 1)[1].split()
    need(stat[0] not in (b'Z', b'X'), 'observer_exited')
    return int(stat[19])


def binding(root, pid, base):
    st = root.stat()
    return dict(run=str(root.resolve()), run_inode=[st.st_dev, st.st_ino], pid=pid,
                start_ticks=start_ticks(pid), boot=base['boot'], coverage_start_ns=base['end_ns'],
                page_size=os.sysconf('SC_PAGE_SIZE'), policy_id=POLICY_ID, policy_digest=POLICY_DIGEST)


def load(path):
    return json.loads(path.read_bytes())


def checked(root, *, final=False, restoring=False):
    root = Path(root); directory = root/'swapwatch'
    ready = load(directory/'ready.json'); beat = load(directory/'heartbeat.json')
    base = load(directory/'baseline.json'); b = base['binding']; st = root.stat()
    need(b['run'] == str(root.resolve()) and b['run_inode'] == [st.st_dev, st.st_ino] and
         b['policy_id'] == POLICY_ID and b['policy_digest'] == POLICY_DIGEST and
         b['page_size'] == os.sysconf('SC_PAGE_SIZE') and b['boot'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(), 'observer_binding')
    need(valid(base['baseline']) and b['coverage_start_ns'] == base['baseline']['end_ns'] and base['baseline']['boot'] == b['boot'] and
         ready['baseline'] == base['baseline'] and ready['binding'] == b == beat['binding'] and
         ready['seq'] == 1 <= beat['seq'] and b['coverage_start_ns'] < ready['coverage_end_ns'] <= beat['coverage_end_ns'], 'observer_coverage')
    failure = directory/'failure.json'
    if failure.exists():
        f = load(failure); need(f['binding'] == b and restoring and not final, 'hierarchy_guard_failed')
    need(not beat['failed'] or restoring and not final, 'hierarchy_guard_failed')
    if final:
        end = load(directory/'clean.json')
        need(end['binding'] == b and end['passed'] is True and end['seq'] == end['samples'] == beat['seq'] and
             end['coverage_end_ns'] == beat['coverage_end_ns'] == end['last']['end_ns'] == end['paging']['end_ns'] and
             end['baseline'] == base['baseline'] and end['last']['oom_kill'] == end['baseline']['oom_kill'] and
             not end['paging']['violations'] and all(end[k] == end['paging'][k] == end['last'][c]-end['baseline'][c]
             for k,c in (('swap_in_pages','pswpin'),('swap_out_pages','pswpout'))), 'invalid_final_receipt')
        return end
    need(start_ticks(b['pid']) == b['start_ticks'] and 0 <= time.monotonic_ns() - beat['coverage_end_ns'] < MAX_GAP, 'stale_hierarchy_heartbeat')
    return beat


def require_fresh(root, *, restoring=False):
    try:
        return checked(root, restoring=restoring)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise RuntimeError('invalid_observer_evidence') from exc
