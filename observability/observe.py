"""Local, opt-in Strata history collector and evidence index."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import sqlite3
import stat
import time

LIMIT = 4 << 20
FIELDS = ('duration_s', 'first_engine_token_s', 'prompt_total', 'prompt_read', 'reused',
          'output_tokens', 'decode_tok_s', 'drafts_offered', 'drafts_accepted')


def database(folder):
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError('unsafe state directory')
    path = folder / 'index.sqlite'
    if path.is_symlink():
        raise ValueError('unsafe index')
    path.touch(mode=0o600, exist_ok=True)
    path.chmod(0o600)
    db = sqlite3.connect(path)
    db.executescript('''
        CREATE TABLE IF NOT EXISTS campaigns(run TEXT PRIMARY KEY, rows TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS requests(key TEXT PRIMARY KEY, started REAL, data TEXT);
        CREATE INDEX IF NOT EXISTS by_start ON requests(started);
        CREATE TABLE IF NOT EXISTS health(port INTEGER PRIMARY KEY, updated REAL,
            total INTEGER, newest TEXT, warning TEXT, failed INTEGER);
    ''')
    return db


def fetch(port, key_file, *, picker=False):
    if picker:
        from monitoring.picker import read_worker
        from monitoring.setup import secret
        key = secret(key_file, r'[A-Za-z0-9._~+/-]+=*')
        return json.loads(read_worker('/metrics?requests=all', key, LIMIT))
    headers = {'Accept': 'application/json'}
    if key_file:
        if key_file.stat().st_mode & 0o077:
            raise ValueError('unsafe key permissions')
        key = key_file.read_text().strip()
        if not key or not key.isascii() or not key.isprintable():
            raise ValueError('invalid key')
        headers['Authorization'] = 'Bearer ' + key
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=3)
    try:
        conn.request('GET', '/metrics?requests=all', headers=headers)
        response = conn.getresponse()
        if response.status != 200 or response.headers.get_content_type() != 'application/json':
            raise ValueError('unavailable JSON history')
        raw = response.read(LIMIT + 1)
        if len(raw) > LIMIT:
            raise ValueError('response too large')
        return json.loads(raw)
    finally:
        conn.close()


def number(value):
    return value if type(value) in (float, int) and 0 <= value < 1e15 else None


def normalize(port, row):
    if not isinstance(row, dict):
        raise ValueError('invalid record')
    start = number(row.get('time'))
    rid = row.get('id')
    if not isinstance(rid, str) or not rid or start is None or start >= 253402300800:
        raise ValueError('missing request identity')
    identity = json.dumps([port, row.get('gen'), rid, start]).encode()
    values = {k: number(row.get(k)) for k in FIELDS}
    if values['prompt_total'] is None:
        values['prompt_total'] = number(row.get('prompt_tokens'))
    finish = row.get('finish')
    values['finish'] = finish if finish in ('stop', 'length', 'cancelled', 'error', 'tool_calls') else None
    return hashlib.sha256(identity).hexdigest(), start, json.dumps(values)


def ingest(db, port, payload, days, cap):
    if not isinstance(payload, dict) or not isinstance(payload.get('requests'), list):
        raise ValueError('unsupported history')
    totals = payload.get('totals')
    total = number(totals.get('requests')) if isinstance(totals, dict) else None
    records = [normalize(port, row) for row in payload['requests']]
    now = time.time()
    previous = db.execute('SELECT total,newest,warning FROM health WHERE port=?', (port,)).fetchone()
    warning = ''
    if previous:
        count, newest, warning = previous
        if total is not None and count is not None and total < count:
            warning = 'Counter reset / possible restart'
        elif newest and not any(r[0] == newest for r in records):
            warning = 'History discontinuity / possible gap'
    elif total is not None and total > len(records):
        warning = 'Earlier records unavailable'
    with db:
        db.executemany('INSERT OR IGNORE INTO requests VALUES(?,?,?)', records)
        db.execute('DELETE FROM requests WHERE started < ?', (now - days * 86400,))
        db.execute('DELETE FROM requests WHERE rowid IN (SELECT rowid FROM requests ORDER BY started DESC LIMIT -1 OFFSET ?)', (cap,))
        db.execute('REPLACE INTO health VALUES(?,?,?,?,?,0)',
                   (port, now, total, records[0][0] if records else None, warning))


def collect(db, args):
    delay = 15
    while True:
        try:
            payload = fetch(args.port, args.key_file, picker=args.picker)
            ingest(db, args.port, payload, args.days, args.rows)
        except (OSError, ValueError, http.client.HTTPException, RecursionError):
            with db:
                db.execute('INSERT INTO health(port,failed) VALUES(?,1) ON CONFLICT(port) DO UPDATE SET failed=1', (args.port,))
            if args.once or delay == 15:
                print('Collection paused: check worker availability and authentication.', flush=True)
            if args.once:
                return 1
            delay = min(delay * 2, 30 if args.picker else 300)
        else:
            if args.once:
                return 0
            delay = 15
        time.sleep(delay)


def main():
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, default=Path.home()/'.local/state/strata-observe')
    commands = parser.add_subparsers(dest='command', required=True)
    poll = commands.add_parser('collect')
    mode = poll.add_mutually_exclusive_group(required=True)
    mode.add_argument('--once', action='store_true')
    mode.add_argument('--watch', action='store_true')
    poll.add_argument('--port', type=int, default=8080)
    poll.add_argument('--key-file', type=Path)
    poll.add_argument('--picker', action='store_true', help='Follow verified local Qwen4 Strata workers')
    poll.add_argument('--days', type=int, default=7)
    poll.add_argument('--rows', type=int, default=5000)
    commands.add_parser('import-run').add_argument('root', type=Path)
    commands.add_parser('report').add_argument('--grafana', help='Loopback dashboard URL without query')
    commands.add_parser('purge')
    args = parser.parse_args()
    if args.command == 'collect' and args.picker and (args.port != 8080 or not args.key_file):
        parser.error('--picker requires --key-file and port 8080')
    if args.command == 'collect' and not (0 < args.port < 65536 and 0 < args.days <= 3650 and 0 < args.rows <= 100000):
        parser.error('Invalid port, retention days or row cap')
    db = database(args.state)
    try:
        if args.command == 'collect':
            return collect(db, args)
        if args.command == 'import-run':
            from campaigns import import_run
            with db:
                import_run(db, args.root)
        elif args.command == 'report':
            from explorer import render
            html = render(db, args.grafana)
            temp = args.state / 'report.tmp'
            temp.unlink(missing_ok=True)
            with temp.open('x') as out:
                out.write(html)
            temp.replace(args.state / 'report.html')
        else:
            with db:
                db.execute('PRAGMA secure_delete=ON')
                for table in ('requests', 'campaigns', 'health'):
                    db.execute('DELETE FROM ' + table)
            for name in ('report.html', 'report.tmp'):
                (args.state / name).unlink(missing_ok=True)
    finally:
        db.close()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, sqlite3.Error):
        raise SystemExit('Operation failed. Check input, permissions and local state.') from None
