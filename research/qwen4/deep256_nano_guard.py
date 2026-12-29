"""Private Nano worker invariants and continuous host paging coverage."""
from pathlib import Path
import threading
import time

import picker_paging


def worker(cg, owner):
    """The transient unit is fresh: even past swap or OOM activity is fatal."""
    if (cg['status'] != 'observed' or not owner['group'] or not owner['invocation']
            or type(owner['inode']) is not int or owner['inode'] <= 0 or type(cg['inode']) is not int
            or any(cg[k] != owner[k] for k in ('group', 'invocation', 'inode'))):
        raise RuntimeError('Nano cgroup identity lost')
    counters = (cg['memory.swap.current'], cg['memory.stat']['pswpin'], cg['memory.stat']['pswpout'],
                cg['memory.events']['oom'], cg['memory.events']['oom_kill'])
    if cg['memory.swap.max'] != '0' or any(type(n) is not int or n != 0 for n in counters):
        raise RuntimeError('Nano cgroup swap, OOM or invalid counters')


def _counters():
    # No GPU queries, systemd calls or journal parsing on the sampler thread.
    with Path('/proc/vmstat').open() as stream:
        row = {k: int(v) for k, v in map(str.split, stream) if k in picker_paging.COUNTERS}
    row['end_ns'] = time.monotonic_ns()
    return row


class Host:
    """One host window across admission, both blocking switches and the panel."""
    def __init__(self, pager, boot_id, *, trace=None):
        self.boot_id = boot_id
        self.paging = pager(_counters())
        self.trace = trace
        if trace is not None:
            trace.observe(self.paging.base)
        self.samples = self.warnings = self.max_elapsed_ns = 0
        self.violations = []
        self.interrupt = None
        self.done = threading.Event()
        self.finished = False
        self.thread = threading.Thread(target=self._watch)

    def _fail(self, reason):
        if reason not in self.violations:
            self.violations.append(reason)
            interrupt = self.interrupt
            if interrupt is not None:
                interrupt()

    def _sample(self):
        try:
            boot = self.boot_id()
            row = _counters()
            row['boot'] = boot
        except (OSError, ValueError, RuntimeError):
            self._fail('missing_host_sample')
            return
        try:
            event = self.paging.observe(row)
        except RuntimeError as exc:
            # Paging emits policy codes only; never persist subprocess errors.
            self._fail(str(exc))
            return
        self.samples += 1
        self.warnings += event['warning']
        self.max_elapsed_ns = max(self.max_elapsed_ns, event['elapsed_ns'])
        for reason in event['violations']:
            self._fail(reason)
        if self.trace is not None:
            self.trace.observe(row)

    def _watch(self):
        # Latch failures, but continue observing through recovery. Always take
        # a final sample *after* verification, even for a fractional interval.
        while not self.done.wait(1):
            self._sample()
        self._sample()
        self.finished = True

    def check(self):
        if self.violations:
            raise RuntimeError('host paging: '+self.violations[0])
        last = self.paging.prev['end_ns']
        if not self.thread.is_alive() or not 0 <= time.monotonic_ns()-last < self.paging.gap:
            raise RuntimeError('missing or stale host observer')

    def finish(self):
        self.done.set()
        self.thread.join()
        p = self.paging
        if not self.finished or not self.samples:
            self._fail('missing_host_sample')
        return dict(policy_id=picker_paging.POLICY_ID, policy_digest=picker_paging.POLICY_DIGEST,
                    page_size=p.size, baseline=p.base, last=p.prev, samples=self.samples,
                    max_gap_ns=p.gap, max_elapsed_ns=self.max_elapsed_ns,
                    swap_in_pages=p.prev['pswpin']-p.base['pswpin'], swap_out_pages=p.prev['pswpout']-p.base['pswpout'],
                    peak_window_bytes=p.peak, peak_interval_bytes=p.peak_interval,
                    warning=bool(self.warnings), warning_intervals=self.warnings, violations=self.violations)
