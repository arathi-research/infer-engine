"""Private, single-boot budget and strictly owned GPU lane for public epochs."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import time

CAPS = {'avx-prefetch': 450, 'cuda-down': 540, 'effort': 480, 'mixed-prefix': 720,
        'cpu-overlap': 510, 'duo': 600, 'quad': 600, 'combined': 900, 'confirm': 600}
TOTAL, RESERVE, LIFETIME = 5400, 180, 86400


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def owned(path, *, mode=None, directory=False):
    st = path.lstat()
    require(path.is_absolute() and path.resolve(strict=True) == path and
            st.st_uid == os.getuid() == os.geteuid() != 0 and
            (stat.S_ISDIR(st.st_mode) if directory else stat.S_ISREG(st.st_mode) and st.st_nlink == 1) and
            (mode is None or stat.S_IMODE(st.st_mode) == mode), 'unsafe private path')
    return st


def private(path, root, issue=None):
    prefix = 'campaign' if issue is None else str(issue)
    require(path.parent == root and re.fullmatch(r'public-'+re.escape(prefix)+r'-[a-zA-Z0-9]{8}', path.name)
            and (issue is None or type(issue) is int and issue > 0), 'wrong public campaign directory')
    owned(path, mode=0o700, directory=True)


def clock():
    # Includes suspend. A suspended observer additionally invalidates the run.
    return time.clock_gettime(time.CLOCK_BOOTTIME)


def _time(t):
    return type(t) in (float, int) and math.isfinite(t) and t >= 0


class Ledger:
    def __init__(self, path, boot, rows):
        self.path, self.boot = path, boot
        self.used, self.tracks, self.issues = 0, set(), set()
        require(rows and rows[0]['event'] == 'init', 'missing campaign start')
        self.start = rows[0]['at']
        self.last = 0
        self.prev = None
        self.pending = None
        for row in rows:
            self._apply(row)
        require(self.pending is None, 'unresolved prior interruption')
        require(self.last <= clock() < self.start + LIFETIME, 'campaign clock rollback or expiry')

    def _apply(self, row):
        require(row['boot'] == self.boot and row['prev'] == self.prev and _time(row['at'])
                and row['at'] >= self.last, 'ledger chronology or boot changed')
        event = row['event']
        if event == 'init':
            require(self.prev is None and row == initial(self.boot, self.start), 'invalid budget')
        elif event == 'reserve':
            issue, track, plan = row['issue'], row['track'], row['plan']
            require(self.pending is None and type(issue) is int and issue > 0 and track in CAPS and
                    issue not in self.issues and track not in self.tracks and re.fullmatch('[0-9a-f]{64}', plan)
                    and row['seconds'] == CAPS[track] and self.used + CAPS[track] <= TOTAL
                    and row['at']+CAPS[track] <= self.start+LIFETIME, 'invalid, repeated or exhausted reservation')
            self.issues.add(issue)
            self.tracks.add(track)
            self.pending = row
        else:
            p = self.pending
            require(event == 'finish' and p and row['issue'] == p['issue'] and row['track'] == p['track']
                    and row['elapsed'] == row['at']-p['at'] and row['outcome'] in ('completed', 'rejected', 'unsafe')
                    and type(row['restored']) is bool, 'invalid reconciliation')
            self.used += row['elapsed']
            self.pending = None
            require(row['restored'] and row['outcome'] != 'unsafe' and row['elapsed'] <= p['seconds'],
                    'unsafe return or overrun: GPU campaign stopped')
        self.last, self.prev = row['at'], digest(row)

    def _append(self, event, at, **fields):
        row = dict(event=event, at=at, boot=self.boot, prev=self.prev, **fields)
        # An unsafe finish must remain durable even though it prohibits replay.
        if event == 'reserve':
            self._apply(row)
        with self.path.open('a') as out:
            out.write(json.dumps(row, allow_nan=False, sort_keys=True)+'\n')
            out.flush()
            os.fsync(out.fileno())
        if event == 'finish':
            self._apply(row)
        return row

    def reserve(self, issue, track, plan):
        return self._append('reserve', clock(), issue=issue, track=track, plan=plan, seconds=CAPS[track])

    def finish(self, restored, outcome):
        at, p = clock(), self.pending
        require(p is not None, 'no open reservation')
        return self._append('finish', at, issue=p['issue'], track=p['track'], elapsed=at-p['at'],
                            restored=restored, outcome=outcome)


def initial(boot, at):
    return dict(event='init', at=at, boot=boot, prev=None, total=TOTAL, caps=CAPS, reserve=RESERVE, lifetime=LIFETIME)


@contextmanager
def locked(directory, root, boot, *, init=False):
    private(directory, root)
    # Lock the directory itself; never replace the locked object when appending.
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log = directory/'ledger.jsonl'
        if init:
            require(not any(directory.iterdir()), 'campaign already initialized')
            row = initial(boot, clock())
            with log.open('x') as out:
                os.fchmod(out.fileno(), 0o600)
                out.write(json.dumps(row, sort_keys=True)+'\n')
                out.flush()
                os.fsync(out.fileno())
            with (directory/'start.json').open('x') as out:
                json.dump(row, out, sort_keys=True)
                os.fchmod(out.fileno(), 0o400)
                out.flush()
                os.fsync(out.fileno())
            os.fsync(fd)
        owned(log, mode=0o600)
        owned(directory/'start.json', mode=0o400)
        with log.open() as stream:
            rows = [json.loads(line) for line in stream]
        require(rows and rows[0] == json.loads((directory/'start.json').read_text()), 'replaced campaign start')
        yield Ledger(log, boot, rows)
    finally:
        os.close(fd)


class Lane:
    """Use the installed coordinator's lock, never its default-on-error read."""
    def __init__(self, coord, run, model):
        self.coord, self.run, self.model = coord, run.name, model

    def _lane(self, doc):
        path = self.coord.COORD_PATH
        owned(path, mode=0o600)
        require(doc == json.loads(path.read_text()) and type(doc['schema_version']) is int
                and doc['schema_version'] == 1, 'unsupported or missing coordination')
        lane = doc['gpu_lane']
        require(isinstance(lane, dict) and all(isinstance(lane[k], str) and lane[k].strip()
                for k in ('owner', 'active_arm', 'state', 'updated_at')) and 'current_run_id' in lane,
                'invalid GPU lane')
        return lane

    def check(self, *, idle=False):
        lane = self._lane(json.loads(self.coord.COORD_PATH.read_text()))
        self._verify(lane, idle)

    def _verify(self, lane, idle):
        if idle:
            require(lane['state'] == 'idle' and lane['current_run_id'] is None, 'GPU already claimed')
        else:
            require(lane['state'] == 'running' and lane['owner'] == 'deep256' and
                    lane['current_run_id'] == self.run, 'GPU claim changed')

    def transition(self, event, active=None):
        require(event in ('claim', 'arm', 'idle', 'blocked'), 'unknown lane event')

        def mutate(doc):
            lane = self._lane(doc)
            self._verify(lane, event == 'claim')
            lane.update(owner='deep256', active_arm=active or self.model, updated_at=self.coord.utcnow(),
                        current_run_id=None if event == 'idle' else self.run,
                        state='running' if event in ('arm', 'claim') else event)

        owned(self.coord.COORD_PATH, mode=0o600)
        self.coord.update(mutate)
