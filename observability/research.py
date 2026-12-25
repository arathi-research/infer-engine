"""Index completed Qwen4 campaigns and atomically publish a private Grafana snapshot."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile

from astra_epochs import read_epoch
from campaigns import _deep, _journal, _open_dir, _phase, _object, _read, _standard, EvidenceError
from historical import historical, workers, WORKERS
from observe import database
from research_dashboard import dashboard, datasource

STATE = Path.home() / '.local/state/strata-observe'
NATIVE = Path.home() / '.local/state/strata-observability/native'
_EPOCH = re.compile(r'epoch([1-9]\d{0,5})-(?:qual-)?[A-Za-z0-9_]+')
_TS = r'\d{8}T\d{6}Z'
# Fixed-depth discovery. Do not descend into build trees, logs or arbitrary names.
_PANELS = {'request-local': {'panels': 'panels'}, 'epoch3': {'guarded': 'guarded'},
           'epoch5': {'window': 'screen', 'repeat': 'repeat'}, 'epoch7': {'window': 'attention'},
           'scorer': {k: k for k in ('measure', 'combined', 'routing-prefill', 'qualification')}}


def _dirs(path):
    fd = _open_dir(path)
    try:
        names = []
        with os.scandir(fd) as entries:
            for i, entry in enumerate(entries):
                if i >= 10000:
                    raise EvidenceError('directory limit')
                if entry.is_dir(follow_symlinks=False):
                    names.append(entry.name)
        return sorted(names)
    finally:
        os.close(fd)


def sources(root):
    for top in _dirs(root):
        path = root / top
        if _EPOCH.fullmatch(top):
            yield path, 'epoch'
        elif re.fullmatch(r'(?:campaign|phase[0-9a-z]*|qualification)-[A-Za-z0-9_-]+', top):
            yield path, 'ledger'
        elif top == 'workers':
            for file in WORKERS:
                yield path / file, 'worker'
        elif top == '_archive':
            yield path, 'archive'
        elif re.fullmatch('deep256-' + _TS, top):
            if (path / 'decision.json').is_file():
                yield path, 'ledger'
                continue
            for child in _dirs(path):
                folder = path / child
                if re.fullmatch(r'campaign-\d+', child):
                    yield folder, 'campaign'
                elif child == 'full':
                    yield folder, 'full'
                elif match := re.fullmatch(r'(epoch9|epoch11)-' + _TS, child):
                    yield folder, 'trace' if match[1] == 'epoch9' else 'offline'
                elif match := re.fullmatch(r'(.+)-' + _TS, child):
                    panels = _PANELS.get(match[1])
                    if panels:
                        for sub in _dirs(folder):
                            tag, _, stamp = sub.rpartition('-')
                            if tag in panels and re.fullmatch(r'\d+|' + _TS, stamp):
                                yield folder / sub, panels[tag]


def _archived(fd, root):
    parent = _open_dir(root)
    try:
        journal = _journal(parent) or []
    finally:
        os.close(parent)
    groups = {}
    for entry in journal:
        match = re.fullmatch(r'(compare-\d+)/(?:A1|B|A2)\.json', str(entry.get('receipt')))
        if match:
            groups.setdefault(match[1], []).append(entry)
    rows = []
    for name, entries in groups.items():
        if len(entries) != 3:
            continue
        try:
            bracket = _phase(fd, entries)
            decision = _object(_read(fd, name + '/decision.json'))
        except (EvidenceError, OSError):
            continue
        for row, arm in zip(bracket, decision['rows']):
            row['Comparison'] = len(rows) // 3 + 1
            row['Experiment'] = 'Archived tuning'
            if re.fullmatch(r'e\d{1,2}-t\d{1,2}-u\d{1,4}(?:-d\d)?', arm['arm']):
                row['Preset'] = arm['arm']
            rows.append(row)
    return rows


def read_source(path, kind):
    if kind == 'epoch':
        rows = read_epoch(path)
        for row in rows:
            row['Epoch'] = int(_EPOCH.fullmatch(path.name)[1])
            row.setdefault('Preset', 'qwen4-strata-256k')
            row.setdefault('Integrity', 'Unverified')
            if 'Policy' in row:
                row['Experiment'] += ' / ' + row['Policy']
            if 'Batch' in row:
                row['Arm'] += ' #' + str(row['Batch'])
        return rows
    fd = _open_dir(path.parent if kind == 'worker' else path)
    try:
        if kind == 'ledger':
            journal = _journal(fd)
            if journal and 'receipt' in journal[0] and 'sha256' in journal[0]:
                rows = _phase(fd, journal)
            else:
                try:
                    decision = _object(_read(fd, 'decision.json'))
                except FileNotFoundError:
                    rows = _standard(fd, journal)
                else:
                    rows = _deep(fd, path, decision, journal)
            for row in rows:
                row['Experiment'] = 'Campaign bracket'
                if '240K continuation wall (s)' in row:
                    row['Wall (s)'] = row['240K continuation wall (s)']
            return rows
        if kind == 'worker':
            return workers(fd, path.name)
        if kind == 'archive':
            return _archived(fd, path.parent)
        return historical(fd, kind)
    finally:
        os.close(fd)


def scan(db, root, refresh=False):
    # Completed roots are immutable. Retry unfinalized sources, never cache a miss.
    existing = dict(db.execute("SELECT run, rows FROM campaigns WHERE run LIKE '%:research'"))
    updates = {}
    invalidated = []
    skipped = 0
    for path, kind in sources(root):
        key = hashlib.sha256(os.fsencode(os.path.abspath(path))).hexdigest() + ':research'
        if not refresh and key in existing:
            continue
        try:
            records = read_source(path, kind)
            if not records:
                raise EvidenceError('incomplete')
            for row in records:
                row['Run'] = key[:10]
                row.setdefault('Comparison', 1)
            encoded = json.dumps(records, allow_nan=False, separators=(',', ':'))
        except (EvidenceError, OSError, TypeError, KeyError, ValueError, IndexError, OverflowError, AttributeError):
            skipped += 1
            if key in existing:
                invalidated.append((key,))
                del existing[key]
            continue
        if existing.get(key) != encoded:
            updates[key] = encoded
    if updates or invalidated:
        with db:
            db.executemany('DELETE FROM campaigns WHERE run=?', invalidated)
            db.executemany('INSERT INTO campaigns(run, rows) VALUES (?, ?) '
                           'ON CONFLICT(run) DO UPDATE SET rows=excluded.rows', updates.items())
        existing.update(updates)
    rows = [row for value in existing.values() for row in json.loads(value)]
    rows.sort(key=lambda r: (-r.get('Epoch', 0), r['Experiment'], r['Run'], r['Comparison']))
    return rows, len(updates), skipped


def publish(path, document):
    content = json.dumps(document, allow_nan=False, separators=(',', ':')).encode()
    if path.exists() and path.read_bytes() == content:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        try:
            temp.write(content)
            temp.flush()
            os.replace(temp.name, path)
        finally:
            Path(temp.name).unlink(missing_ok=True)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Directory containing completed research evidence')
    parser.add_argument('--state', type=Path, default=STATE)
    parser.add_argument('--native', type=Path, default=NATIVE)
    parser.add_argument('--refresh', action='store_true', help='Re-read already indexed final receipts')
    args = parser.parse_args()
    db = database(args.state)
    try:
        rows, changed, skipped = scan(db, args.root, args.refresh)
    finally:
        db.close()
    publish(args.native / 'grafana-provisioning/datasources/research.yml', datasource())
    publish(args.native / 'dashboards/research.json', dashboard(rows))
    epochs = sorted({row['Epoch'] for row in rows if 'Epoch' in row})
    print(f'{len(rows)} rows; {changed} sources updated; {skipped} pending or unsupported; epochs {epochs}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, sqlite3.Error, EvidenceError, ValueError):
        raise SystemExit('Research snapshot unavailable. Check source, provisioning and private state.') from None
