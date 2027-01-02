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
# Do not alter the cap map sealed into the original campaign's init row.
STUDY = 'mtp-stability'
STUDY_CAP = 900
POLICY_CAPS = {'draft-costs': 900, 'expert-placement': 780}
CAPTURE = 'route-capture'
MINIMUM = 'minimum-one'
FRONTIER = 'forced-frontier'
ARITHMETIC = 'expert-arithmetic'
TRACE = 'adaptive-trace'
FUSED = 'fused-ptx'
DENSE = 'dense-mma'
MATRIX_CAPS = {TRACE: 480, FUSED: 420, DENSE: 420}
CHAIN_CAPS = {**POLICY_CAPS, CAPTURE: 480, MINIMUM: 780, FRONTIER: 480, ARITHMETIC: 420, **MATRIX_CAPS}
# Separate one-shot tickets, never available on the original campaign.
SCALE = 'scale-bench'
STREAM = 'q8-stream'
PROJECTIONS = (SCALE, STREAM)
SCALE_CAP = 420
ENGINE = 'cta-engine'
ENGINE_CAP = 780
VERIFIER = 'fixed-verifier'
PREFILL = 'prefill-share'
STEP = 'verifier-step'
VERIFIER_TRACKS = (VERIFIER, PREFILL, STEP)
REVISION = 'revision-panel'
HARD = 'hard-panel'
ARENA = 'arena-window'
PROJECT = 'project-window'
MATCHED = 'matched-window'
RECLAIM_TRACKS = (PROJECT, MATCHED)
NATIVE_CLI = 'native-cli'
NATIVE_PARITY = 'native-parity'
NATIVE_PREFILL = 'native-prefill'
NATIVE_SESSION = 'native-session'
NATIVE_REPAIRS = 'native-repairs'
NATIVE_PAYBACK = 'native-payback'
NATIVE_GDN = 'native-gdn'
NATIVE_FIRST = 'native-first'
NATIVE_QUALIFY = 'native-qualify'
NATIVE_RELEASE = 'native-release'
NATIVE_TAIL = 'native-tail'
PROBE_TAIL = ('B1', 'B2', 'A2')
FIXED_PLACEMENTS = (NATIVE_FIRST, NATIVE_QUALIFY, NATIVE_RELEASE, NATIVE_TAIL)
NATIVE_LONG = 'native-long'
NATIVE_SESSIONS = (NATIVE_SESSION, NATIVE_REPAIRS, NATIVE_PAYBACK, NATIVE_GDN, *FIXED_PLACEMENTS, NATIVE_LONG)
NATIVE_CANARY = 'native-canary'
GLIMMER_CUDA = 'glimmer-cuda'
NATIVE_COMPARISONS = (NATIVE_PARITY, NATIVE_PREFILL, NATIVE_CANARY, *NATIVE_SESSIONS)
ENGINE_CAPS = {ENGINE: ENGINE_CAP, REVISION: ENGINE_CAP, HARD: 900, ARENA: 900, NATIVE_CLI: 420,
               NATIVE_PARITY: 1080, NATIVE_PREFILL: 1080, NATIVE_CANARY: 600,
               **dict.fromkeys(NATIVE_SESSIONS, 1320), NATIVE_LONG: 5760,
               **dict.fromkeys(RECLAIM_TRACKS, 900), **dict.fromkeys(VERIFIER_TRACKS, 480)}


def limit(track):
    if track == GLIMMER_CUDA:
        return 5400
    if track in ENGINE_CAPS:
        return ENGINE_CAPS[track]
    if track in PROJECTIONS:
        return SCALE_CAP
    if track in CHAIN_CAPS:
        return CHAIN_CAPS[track]
    return STUDY_CAP if track == STUDY else CAPS[track]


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
    caps = CAPS
    total = TOTAL

    def __init__(self, path, boot, rows):
        self.path, self.boot = path, boot
        self.used, self.tracks, self.issues = 0, set(), set()
        require(rows and rows[0]['event'] == 'init', 'missing campaign start')
        self.start = rows[0]['at']
        self.last = 0
        self.prev = None
        self.pending = None
        self._replay(rows)

    def _replay(self, rows):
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
            require(self.pending is None and type(issue) is int and issue > 0 and track in self.caps and
                    issue not in self.issues and track not in self.tracks and re.fullmatch('[0-9a-f]{64}', plan)
                    and row['seconds'] == self.caps[track] and self.used + row['seconds'] <= self.total
                    and row['at']+row['seconds'] <= self.start+LIFETIME, 'invalid, repeated or exhausted reservation')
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
        first = event == 'reserve' and (row['track'] in (STUDY, GLIMMER_CUDA, *ENGINE_CAPS, *PROJECTIONS)
                                        or row['track'] in CHAIN_CAPS)
        if event == 'reserve':
            self._apply(row)
        if first:
            # One immutable reservation witness. Losing the journal must not
            # turn an interrupted or completed run into a free second attempt.
            with self.path.with_suffix('.json').open('x') as witness:
                os.fchmod(witness.fileno(), 0o400)
                json.dump(row, witness, allow_nan=False, sort_keys=True)
                witness.flush()
                os.fsync(witness.fileno())
        with self.path.open('x' if first else 'a') as out:
            if first:
                os.fchmod(out.fileno(), 0o600)
            out.write(json.dumps(row, allow_nan=False, sort_keys=True)+'\n')
            out.flush()
            os.fsync(out.fileno())
        if event == 'finish':
            self._apply(row)
        return row

    def reserve(self, issue, track, plan):
        require(track in self.caps, 'unauthorized campaign track')
        return self._append('reserve', clock(), issue=issue, track=track, plan=plan, seconds=self.caps[track])

    def finish(self, restored, outcome):
        at, p = clock(), self.pending
        require(p is not None, 'no open reservation')
        return self._append('finish', at, issue=p['issue'], track=p['track'], elapsed=at-p['at'],
                            restored=restored, outcome=outcome)


def initial(boot, at):
    return dict(event='init', at=at, boot=boot, prev=None, total=TOTAL, caps=CAPS, reserve=RESERVE, lifetime=LIFETIME)


def _reviewed(directory, fd, boot, rows, sha, review):
    """One explicitly reviewed remainder, never a reset or a retry of the probe."""
    from deep256_campaign_handoff import verify

    require(len(rows) == 3, 'expected a single stopped diagnostic')
    start, reservation, end = rows
    path = directory/'remainder.jsonl'
    marker = directory/'paging-review.json'
    ledger = Ledger(path, boot, [start])
    ledger._apply(reservation)
    require(reservation['event'] == 'reserve' and reservation['track'] == 'cuda-down'
            and _time(end['at']) and reservation['at'] <= end['at'] <= clock()
            and end == dict(event='finish', boot=boot, issue=reservation['issue'], track='cuda-down',
                            prev=digest(reservation), at=end['at'], elapsed=end['at']-reservation['at'],
                            outcome='unsafe', restored=True) and end['restored'] is True
            and end['elapsed'] <= reservation['seconds'], 'not a reconciled diagnostic stop')
    if review is None:
        owned(marker, mode=0o400)
        header = json.loads(marker.read_text())
        run = directory.parent/header['run']
        at = header['at']
    else:
        run, at = review, clock()
    private(run, directory.parent, reservation['issue'])
    require(_time(at) and end['at'] <= at <= clock(), 'invalid paging review time')
    proof = verify(run, reservation, end, boot)
    expected = dict(event='review', at=at, boot=boot, run=run.name, prev=digest(end), sha256=sha, proof=proof)
    if review is not None:
        # Exclusive files and the existing directory lock prevent a second
        # review from bypassing a spent or interrupted follow-on reservation.
        require(not path.exists() and not marker.exists(), 'remainder already opened')
        for target, mode in ((marker, 0o400), (path, 0o600)):
            with target.open('x') as out:
                os.fchmod(out.fileno(), mode)
                out.write(json.dumps(expected, sort_keys=True)+'\n')
                out.flush()
                os.fsync(out.fileno())
        os.fsync(fd)
        header = expected
    owned(path, mode=0o600)
    with path.open() as stream:
        following = [json.loads(line) for line in stream]
    require(following and following[0] == header == expected, 'changed review or diagnostic evidence')
    # Preserve the original boot, clock, reservation, issue, charge and caps.
    # Neither the CPU-only negative result nor the CUDA probe may run again.
    ledger.tracks.add('avx-prefetch')
    ledger.used, ledger.pending = end['elapsed'], None
    ledger.last, ledger.prev = at, digest(header)
    ledger._replay(following[1:])
    return ledger


def stability_ledger(ledger, parent):
    """Continue the locked, reviewed budget without writing to either old journal."""
    prior = ledger.path
    require(prior.name == 'remainder.jsonl' and hashlib.sha256(prior.read_bytes()).hexdigest() == parent and
            ledger.tracks == {'cuda-down', 'avx-prefetch', 'effort', 'mixed-prefix', 'cpu-overlap', 'duo'},
            'unmatched stability predecessor')
    _single_window(ledger, STUDY)


def _single_window(ledger, track):
    path = ledger.path.with_name(track+'.jsonl')
    witness = path.with_suffix('.json')
    ledger.path = path
    ledger.caps = {track: limit(track)}
    if any(p.exists() or p.is_symlink() for p in (path, witness)):
        owned(witness, mode=0o400)
        owned(path, mode=0o600)
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        require(0 < len(rows) <= 2 and rows[0] == json.loads(witness.read_bytes()) and rows[0]['event'] == 'reserve',
                'changed single-window reservation')
        ledger._replay(rows)
        return rows[-1]['outcome']


def policy_ledger(ledger, track, parent):
    """Continue the locked single-boot chain, never issuing a second attempt."""
    require(ledger.path.name == STUDY+'.jsonl' and STUDY in ledger.tracks and track in CHAIN_CAPS,
            'missing stability handback or unknown policy')
    history = [STUDY]
    for name in CHAIN_CAPS:
        if name == track:
            if track == CAPTURE:
                require(history == [STUDY, *POLICY_CAPS], 'capture requires both policy handbacks')
            if track == MINIMUM:
                require(history == [STUDY, *POLICY_CAPS, CAPTURE], 'minimum-one requires the full capture chain')
            if track == FRONTIER:
                require(history == [STUDY, *POLICY_CAPS, CAPTURE, MINIMUM], 'missing minimum-one handback')
            if track == ARITHMETIC:
                require(history == [STUDY, *POLICY_CAPS, CAPTURE, MINIMUM, FRONTIER], 'missing forced handback')
            if track in MATRIX_CAPS:
                prefix = [STUDY, *POLICY_CAPS, CAPTURE, MINIMUM, FRONTIER, ARITHMETIC]
                require(history[:len(prefix)] == prefix, 'incomplete arithmetic handback chain')
            require(hashlib.sha256(ledger.path.read_bytes()).hexdigest() == parent,
                    'changed policy predecessor')
            _single_window(ledger, name)
        elif any(os.path.lexists(ledger.path.with_name(name+ext)) for ext in ('.json', '.jsonl')):
            require(ledger.path.stem != track, 'later policy already reserved')
            outcome = _single_window(ledger, name)
            if name == CAPTURE:
                require(outcome == 'completed', 'minimum-one requires a completed capture')
            if name == MINIMUM:
                require(outcome == 'rejected', 'expected a rejected minimum-one comparison')
            if name == ARITHMETIC:
                require(outcome == 'completed', 'matrix work requires completed arithmetic')
            history.append(name)
    return tuple(history)


@contextmanager
def locked(directory, root, boot, *, init=False, after_paging=None, review=None):
    private(directory, root)
    require(not (init and after_paging is not None) and (review is None or after_paging is not None),
            'paging review requires the original ledger digest')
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
        raw = log.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        require(rows and rows[0] == json.loads((directory/'start.json').read_text()), 'replaced campaign start')
        if after_paging is None:
            yield Ledger(log, boot, rows)
        else:
            require(hashlib.sha256(raw).hexdigest() == after_paging, 'wrong reviewed ledger digest')
            ledger = _reviewed(directory, fd, boot, rows, after_paging, review)
            if any(os.path.lexists(directory/(STUDY+ext)) for ext in ('.json', '.jsonl')):
                # Earlier audits still read the exact prior charges. They can
                # no longer append a competing successor to this branch.
                ledger.caps = {}
            yield ledger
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
