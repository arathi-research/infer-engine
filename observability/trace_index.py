"""Merge asynchronous OMP metadata with the existing read-only usage index."""
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import time

from research import NATIVE, publish
from traces import connect, ingest, model_label, prune, tool_label
from trace_view import build, explorer, snapshot

STATE = Path.home() / '.local/state/strata-traces'
STATS = Path.home() / '.omp/stats.db'
EFFORTS = ('off', 'minimal', 'low', 'medium', 'high', 'xhigh', 'max')
HEX = re.compile('[0-9a-f]{64}')


def _elapsed(x):
    return x if type(x) in (float, int) and 0 <= x < 1e12 and math.isfinite(x) else None


def record(db, row, now):
    if not isinstance(row, dict):
        return False
    chain, key, ts = row.get('chain'), row.get('id'), row.get('ts')
    if (not isinstance(chain, list) or not 1 <= len(chain) <= 33
            or not all(isinstance(s, str) and HEX.fullmatch(s) for s in [key, *chain])
            or len(set(chain)) != len(chain) or type(ts) is not int
            or not now - 30 * 86400000 <= ts <= now + 60000
            or type(row.get('failed')) is not bool):
        return False
    kind = row.get('kind')
    if kind == 'turn':
        counts = [row.get(k, 0) for k in ('input', 'output', 'cache_read', 'cache_write')]
        if not all(type(v) is int and 0 <= v < 10**12 for v in counts) or not isinstance(row.get('model'), str):
            return False
    elif kind != 'tool' or not isinstance(row.get('name'), str) or _elapsed(row.get('ms')) is None:
        return False
    db.executemany('INSERT OR IGNORE INTO agents(id,root,parent) VALUES (?,?,?)',
                   ((agent, chain[0], chain[i-1] if i else None) for i, agent in enumerate(chain)))
    if kind == 'tool':
        db.execute('''INSERT INTO tools(id,agent,ts,name,failed) VALUES (?,?,?,?,?)
                      ON CONFLICT(id) DO UPDATE SET failed=excluded.failed''',
                   (key, chain[-1], ts, tool_label(row['name']), row['failed']))
        db.execute('INSERT OR REPLACE INTO tool_timings VALUES (?,?,?)', (key, ts, row['ms']))
    else:
        db.execute('''INSERT OR IGNORE INTO turns(id,agent,ts,model,input,output,cache_read,cache_write,ms,ttft,failed)
                      VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                   (key, chain[-1], ts, model_label(row['model']), *counts, _elapsed(row.get('ms')),
                    _elapsed(row.get('ttft')), row['failed']))
        if row.get('effort') in EFFORTS:
            db.execute('INSERT OR REPLACE INTO turn_efforts VALUES (?,?)', (key, row['effort']))
    return True


def drain(db, inbox):
    mode = inbox.lstat()
    if not stat.S_ISDIR(mode.st_mode) or mode.st_uid != os.getuid() or mode.st_mode & 0o077:
        raise ValueError('unsafe inbox')
    db.executescript('''
        CREATE TABLE IF NOT EXISTS turn_efforts(id TEXT PRIMARY KEY, effort TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS tool_timings(id TEXT PRIMARY KEY, started INTEGER, ms REAL NOT NULL);
    ''')
    now = int(time.time() * 1000)
    files = []
    accepted = 0
    with db, os.scandir(inbox) as entries:
        for entry in entries:
            if not entry.is_file(follow_symlinks=False) or not re.fullmatch(r'[0-9a-f-]{36}\.json', entry.name):
                continue
            with os.fdopen(os.open(entry.path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as f:
                data = f.read(4097)
            if len(data) <= 4096:
                try:
                    row = json.loads(data)
                except (ValueError, RecursionError):
                    row = None
                accepted += record(db, row, now)
            files.append(entry.path)
            if len(files) == 4096:
                break
        db.execute('DELETE FROM turn_efforts WHERE NOT EXISTS (SELECT 1 FROM turns WHERE id=turn_efforts.id)')
        db.execute('DELETE FROM tool_timings WHERE NOT EXISTS (SELECT 1 FROM tools WHERE id=tool_timings.id)')
    # Committed first: interrupted cleanup is just an idempotent replay.
    for path in files:
        Path(path).unlink(missing_ok=True)
    return accepted, len(files) - accepted


def source_stamp(path):
    stamp = []
    for file in (path, Path(str(path) + '-wal')):
        try:
            s = file.stat()
        except FileNotFoundError:
            stamp.append(None)
        else:
            stamp.append([s.st_ino, s.st_size, s.st_mtime_ns])
    return stamp


def main():
    os.umask(0o077)
    path = STATE / 'traces.sqlite'
    before = source_stamp(path)
    db = connect(STATE)
    try:
        inbox = STATE / 'inbox'
        inbox.mkdir(mode=0o700, exist_ok=True)
        stamp = source_stamp(STATS)
        checkpoint = STATE / 'published.json'
        previous = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        refresh = '--refresh' in sys.argv
        if stamp[0] and (refresh or previous.get('stats') != stamp):
            ingest(db, STATS)
        else:
            with db:
                prune(db)
        accepted, discarded = drain(db, inbox)
        dashboard = NATIVE / 'dashboards/agent-traces.json'
        page = STATE / 'explorer.html'
        # Only advance the checkpoint after both surfaces are durable. A failed
        # publish must retry even when the next timer sees an empty inbox.
        if (not refresh and not db.total_changes and previous == {'stats': stamp, 'index': before}
                and dashboard.exists() and page.exists()):
            return
        sessions = snapshot(db)
        publish(dashboard, build(sessions))
        explorer(page, sessions)
        print(f'{len(sessions)} sessions; {accepted} live events; {discarded} invalid or expired')
    finally:
        db.close()
    # WAL checkpointing can change the file signature as the last connection closes.
    publish(checkpoint, {'stats': stamp, 'index': source_stamp(path)})


if __name__ == '__main__':
    try:
        main()
    except (OSError, sqlite3.Error, ValueError):
        raise SystemExit('Trace indexing failed. Check private directories, OMP stats format and provisioning.') from None
