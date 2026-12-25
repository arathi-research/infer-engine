"""Import bounded, read-only campaign evidence into the caller's transaction."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat

_LIMIT = 8 * 1024 * 1024
_ARMS = ('A1', 'B', 'A2')
_METRICS = {
    'code_decode_tps': 'Code decode (tok/s)',
    'decode_tps': 'Decode (tok/s)',
    'cold_128k_ttft_s': 'Cold 128K TTFT (s)',
    'cached_ttft_s': 'Cached TTFT (s)',
    'continuation_240k_wall_s': '240K continuation wall (s)',
    'passed_cases': 'Quality passed', 'total_cases': 'Quality total',
    'solved': 'Holdouts solved', 'sustained_count': 'Sustained count',
    'ttft_s': 'TTFT (s)', 'prefill_4k_tps': '4K prefill (tok/s)',
    'prefill_4k_ttft_s': '4K prefill TTFT (s)',
}


class EvidenceError(Exception):
    pass


def _parts(path):
    if not isinstance(path, str) or not path or '\x00' in path:
        raise EvidenceError('invalid')
    p = Path(path)
    if p.is_absolute() or any(x in ('.', '..') for x in path.split('/')):
        raise EvidenceError('invalid')
    return p.parts


def _open_dir(root):
    # Walk from the filesystem root; no component, including root, may be a symlink.
    path = Path(os.path.abspath(root))
    fd = os.open('/', os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
            os.close(fd)
            fd = child
        return fd
    except BaseException:
        os.close(fd)
        raise


def _read(fd, path):
    parts = _parts(path)
    parent = os.dup(fd)
    try:
        for part in parts[:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = child
        f = os.open(parts[-1], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        try:
            if not stat.S_ISREG(os.fstat(f).st_mode):
                raise EvidenceError('invalid')
            with os.fdopen(f, 'rb', closefd=False) as stream:
                data = stream.read(_LIMIT + 1)
            if len(data) > _LIMIT:
                raise EvidenceError('invalid')
            return data
        finally:
            os.close(f)
    finally:
        os.close(parent)


def _json(data):
    try:
        def unique(pairs):
            obj = {}
            for k, v in pairs:
                if k in obj:
                    raise ValueError()
                obj[k] = v
            return obj
        return json.loads(data, object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, UnicodeError, RecursionError):
        raise EvidenceError('invalid') from None


def _object(data):
    obj = _json(data)
    if not isinstance(obj, dict):
        raise EvidenceError('invalid')
    return obj


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _summary(row, doc):
    summary = doc.get('summary')
    if not isinstance(summary, dict):
        raise EvidenceError('invalid')
    for key, label in _METRICS.items():
        if key in summary:
            row[label] = _number(summary[key])
    if type(summary.get('correct')) is bool:
        row['Quality correct'] = summary['correct']
    metrics = doc.get('metrics')
    if isinstance(metrics, dict):
        for key, label in _METRICS.items():
            values = metrics.get(key)
            if isinstance(values, list) and all(_number(v) is not None for v in values):
                row[label + ' samples'] = len(values)
    if 'gpu_free_min_mib' in doc:
        row['Minimum free VRAM (MiB)'] = _number(doc['gpu_free_min_mib'])
    return row


def _decision(doc):
    if type(doc.get('passed')) is not bool:
        raise EvidenceError('unverified')
    if 'valid' in doc and type(doc['valid']) is not bool:
        raise EvidenceError('invalid')
    if doc.get('valid') is False:
        return 'Invalid recorded decision'
    return 'Recorded pass' if doc['passed'] else 'Recorded fail'


def _journal(fd):
    try:
        raw = _read(fd, 'ledger.jsonl')
    except FileNotFoundError:
        return None
    if not raw or not raw.endswith(b'\n'):
        raise EvidenceError('incomplete')
    lines = raw.splitlines()
    if len(lines) > 10000:
        raise EvidenceError('invalid')
    return [_object(line) for line in lines if line.strip()]


def _phase(fd, journal):
    groups = {}
    for entry in journal:
        path, digest = entry.get('receipt'), entry.get('sha256')
        if not isinstance(path, str) or not isinstance(digest, str) or not re.fullmatch(r'[0-9a-f]{64}', digest):
            raise EvidenceError('invalid')
        parts = _parts(path)
        if len(parts) != 2 or parts[-1] not in tuple(a + '.json' for a in _ARMS):
            raise EvidenceError('invalid')
        raw = _read(fd, path)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise EvidenceError('unverified')
        doc = _object(raw)
        arm = parts[-1][:-5]
        group = groups.setdefault(parts[0], {})
        if arm in group:
            raise EvidenceError('invalid')
        group[arm] = doc
    if not groups:
        raise EvidenceError('incomplete')
    rows = []
    for index, (group, arms) in enumerate(sorted(groups.items()), 1):
        if set(arms) != set(_ARMS):
            raise EvidenceError('incomplete')
        decision = _object(_read(fd, group + '/decision.json'))
        status = _decision(decision)
        recorded_rows = decision.get('rows')
        control, candidate = decision.get('control'), decision.get('candidate')
        if (not isinstance(recorded_rows, list) or len(recorded_rows) != 3
                or not isinstance(control, str) or not isinstance(candidate, str)
                or control == candidate):
            raise EvidenceError('unverified')
        for arm, expected, recorded in zip(_ARMS, (control, candidate, control), recorded_rows):
            if (not isinstance(recorded, dict) or recorded.get('arm') != expected
                    or ('arm' in arms[arm] and arms[arm]['arm'] != expected)
                    or recorded.get('summary') != arms[arm].get('summary')):
                raise EvidenceError('unverified')
        for arm in _ARMS:
            doc = arms[arm]
            if doc.get('error') or doc.get('stage') not in (None, 'complete', 'completed', 'done'):
                status = 'Blocked'
        for arm in _ARMS:
            rows.append(_summary({'Comparison': index, 'Arm': arm, 'Decision': status,
                                  'Integrity': 'SHA-256 verified'}, arms[arm]))
    return rows


def _directory(fd, path):
    parent = os.dup(fd)
    try:
        for part in _parts(path):
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
            os.close(parent)
            parent = child
        names = os.listdir(parent)
        if len(names) > 10000:
            raise EvidenceError('invalid')
        return names
    finally:
        os.close(parent)


def _deep(fd, root, decision, journal):
    if journal is not None and any(not isinstance(e.get('event'), str) for e in journal):
        raise EvidenceError('invalid')
    if journal and any(e['event'] == 'return-blocked' for e in journal):
        raise EvidenceError('failed recovery')
    restored = decision.get('restored')
    if restored is False:
        raise EvidenceError('failed recovery')
    if restored is not True:
        raise EvidenceError('incomplete')
    work = decision.get('work')
    if not isinstance(work, str):
        raise EvidenceError('invalid')
    if Path(work).is_absolute():
        try:
            work = str(Path(work).relative_to(Path(os.path.abspath(root))))
        except ValueError:
            raise EvidenceError('invalid') from None
    _parts(work)
    decisions = decision.get('decisions')
    if not isinstance(decisions, (list, dict)) or not decisions:
        raise EvidenceError('incomplete')
    rounds = [n for n in _directory(fd, work) if re.fullmatch(r'round-[1-9][0-9]*', n)]
    if not rounds or len(rounds) > 100:
        raise EvidenceError('incomplete')
    rows = []
    comparisons = []
    for rnd in sorted(rounds):
        base = work + '/' + rnd
        groups = {}
        for name in _directory(fd, base):
            match = re.fullmatch(r'[0-9]+-([A-Za-z0-9_]+)-(A1|B|A2)', name)
            if not match:
                continue
            candidate, arm = match.groups()
            group = groups.setdefault(candidate, {})
            if arm in group:
                raise EvidenceError('invalid')
            group[arm] = name
        if not groups:
            raise EvidenceError('incomplete')
        comparisons.extend((rnd, base, candidate, arms) for candidate, arms in sorted(groups.items()))
    for rnd, base, candidate, arms in comparisons:
            if set(arms) != set(_ARMS):
                raise EvidenceError('incomplete')
            # Decisions are recorded by the producer. Do not infer a verdict from metrics.
            recorded = None
            if isinstance(decisions, dict):
                by_round = decisions.get(rnd)
                if isinstance(by_round, dict):
                    recorded = by_round.get(candidate)
                elif sum(c == candidate for _, _, c, _ in comparisons) == 1:
                    recorded = decisions.get(candidate)
            elif len(comparisons) == 1 and len(decisions) == 1:
                recorded = decisions[0]
            status = _decision(recorded) if isinstance(recorded, dict) else 'Unverified decision'
            blocked = invalid = False
            for arm in _ARMS:
                prefix = base + '/' + arms[arm] + '/'
                result = _object(_read(fd, prefix + 'result.json'))
                safety = _object(_read(fd, prefix + 'safety.json'))
                if result.get('arm') != arms[arm]:
                    raise EvidenceError('unverified')
                blocked |= bool(safety.get('error')) or result.get('safety_ok') is not True
                invalid |= result.get('valid') is not True
                row = _summary({'Round': int(rnd[6:]), 'Comparison': len(rows) // 3 + 1,
                                'Arm': arm, 'Recovery': 'Restored', 'Integrity': 'Unverified'}, result)
                row['Minimum free VRAM (MiB)'] = _number(safety.get('gpu_free_min_mib'))
                rows.append(row)
            if blocked:
                status = 'Blocked'
            elif invalid:
                status = 'Invalid recorded decision'
            for row in rows[-3:]:
                row['Decision'] = status
    return rows


def _standard(fd, journal):
    if not journal or any(not isinstance(e.get('event'), str) for e in journal):
        raise EvidenceError('invalid')
    recoveries = [e['event'] for e in journal if e['event'] in ('restored', 'return-blocked')]
    if not recoveries:
        raise EvidenceError('incomplete')
    if recoveries[-1] != 'restored':
        raise EvidenceError('failed recovery')
    names = os.listdir(fd)
    if len(names) > 10000:
        raise EvidenceError('invalid')
    workdirs = [name for name in names if re.fullmatch(r'campaign-[A-Za-z0-9_-]+', name)]
    if not workdirs:
        raise EvidenceError('incomplete')
    rows = []
    for work in sorted(workdirs):
        names = _directory(fd, work)
        groups = {}
        for name in names:
            match = re.fullmatch(r'[0-9]+-([A-Za-z0-9_-]+)-(A1|B|A2)', name)
            if match:
                tag, arm = match.groups()
                group = groups.setdefault(tag, {})
                if arm in group:
                    raise EvidenceError('invalid')
                group[arm] = name
        for tag, arms in sorted(groups.items()):
            if set(arms) != set(_ARMS):
                raise EvidenceError('incomplete')
            if not any(e.get('event') == 'decision' and e.get('arm') == tag for e in journal):
                raise EvidenceError('incomplete')
            status = _decision(_object(_read(fd, work + '/' + tag + '-decision.json')))
            comparison = len(rows) // 3 + 1
            blocked = invalid = False
            for arm in _ARMS:
                prefix = work + '/' + arms[arm] + '/'
                result = _object(_read(fd, prefix + 'result.json'))
                safety = _object(_read(fd, prefix + 'safety.json'))
                if result.get('arm') != arms[arm]:
                    raise EvidenceError('unverified')
                blocked |= bool(safety.get('error')) or result.get('safety_ok') is not True
                invalid |= result.get('valid') is not True
                row = _summary({'Comparison': comparison, 'Arm': arm,
                                'Recovery': 'Restored', 'Integrity': 'Unverified'}, result)
                row['Minimum free VRAM (MiB)'] = _number(safety.get('gpu_free_min_mib'))
                rows.append(row)
            if blocked:
                status = 'Blocked'
            elif invalid:
                status = 'Invalid recorded decision'
            for row in rows[-3:]:
                row['Decision'] = status
    if not rows:
        raise EvidenceError('incomplete')
    return rows


def import_run(db: sqlite3.Connection, root: Path) -> None:
    """Replace this root's index atomically within the caller's transaction."""
    run = hashlib.sha256(os.fsencode(os.path.abspath(root))).hexdigest()
    try:
        fd = _open_dir(root)
        try:
            journal = _journal(fd)
            if journal and 'receipt' in journal[0]:
                rows = _phase(fd, journal)
            else:
                try:
                    decision = _object(_read(fd, 'decision.json'))
                except FileNotFoundError:
                    rows = _standard(fd, journal)
                else:
                    rows = _deep(fd, root, decision, journal)
        finally:
            os.close(fd)
    except EvidenceError as exc:
        rows = [{'Status': str(exc).capitalize()}]
    except FileNotFoundError:
        rows = [{'Status': 'Incomplete'}]
    except (OSError, ValueError, TypeError, OverflowError, RecursionError):
        rows = [{'Status': 'Invalid'}]
    db.execute('INSERT INTO campaigns(run, rows) VALUES (?, ?) '
               'ON CONFLICT(run) DO UPDATE SET rows=excluded.rows',
               (run, json.dumps(rows, allow_nan=False, separators=(',', ':'))))
