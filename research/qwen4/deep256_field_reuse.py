"""Observed native reuse and engine first-token time; no client or task attribution."""
from contextlib import closing
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
import sqlite3
from statistics import median

from deep256_panel import Invalid, _json, need


_END = int(datetime(2026, 12, 29, 1, 48, 39, tzinfo=timezone.utc).timestamp())
_WINDOW = [_END - 7 * 86400, _END]
_FIELDS = ('prompt_total', 'prompt_read', 'reused', 'first_engine_token_s', 'finish')
_FINISH = ('stop', 'tool_calls', 'length', 'cancelled', 'error')


def _number(v):
    return type(v) in (int, float) and 0 <= v < 1e15  # observer normalization


def _project(data):
    try:
        record = _json(data)
    except Invalid:
        record = None
    if not isinstance(record, dict):
        return ['invalid'] * len(_FIELDS)
    row = []
    for key in _FIELDS:
        value = record.get(key)
        if value is not None and not (value in _FINISH if key == 'finish' else _number(value)):
            value = 'invalid'
        row.append(value)
    return row


def freeze(database: Path, destination: Path) -> str:
    """Project one read snapshot, retaining multiplicity but not request order or identity."""
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        db.text_factory = bytes
        query = 'SELECT data FROM requests WHERE started >= ? AND started < ?'
        rows = [_project(data) for data, in db.execute(query, _WINDOW)]
    rows.sort(key=repr)
    raw = json.dumps(dict(window=_WINDOW, count=len(rows), rows=rows),
                     allow_nan=False, separators=(',', ':')).encode()
    fd = os.open(destination, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'wb') as out:
        os.fchmod(fd, 0o600)
        out.write(raw)
    return sha256(raw).hexdigest()


def _native(total, read, reused):
    if any(n is not None and type(n) is not int for n in (total, read, reused)):
        return 'invalid'
    if None in (total, read, reused):
        return 'missing'
    return 'reconciled' if read + reused == total else 'unreconciled'


def _counts():
    return dict(rows=0, missing=0, invalid=0, missing_fields=dict.fromkeys(_FIELDS, 0),
                finish=dict.fromkeys((*_FINISH, 'missing', 'invalid'), 0),
                native=dict(reconciled=0, unreconciled=0, invalid=0, missing=0))


def _count(counts, row, native):
    # Missing and invalid flags can overlap. Finish and native partitions each sum to rows.
    counts['rows'] += 1
    counts['native'][native] += 1
    counts['finish'][row[-1] or 'missing'] += 1
    counts['invalid'] += native in ('invalid', 'unreconciled') or 'invalid' in row
    if None in row:
        counts['missing'] += 1
        for key, value in zip(_FIELDS, row):
            counts['missing_fields'][key] += value is None


def _group(rows):
    # Charge all reconciled reads, even on failed turns. Compare timed normal finishes only.
    normal = [r for r in rows if r[4] in ('stop', 'tool_calls') and _number(r[3])]
    return dict(rows=len(rows), prompt_read=sum(r[1] for r in rows),
                median_prompt_read=median(r[1] for r in rows) if rows else None,
                normal=len(normal), normal_median_prompt_read=median(r[1] for r in normal) if normal else None,
                normal_median_first_engine_token_s=median(r[3] for r in normal) if normal else None)


def study(source: Path) -> dict:
    raw = source.read_bytes()
    snapshot = _json(raw)
    need(isinstance(snapshot, dict) and set(snapshot) == {'window', 'count', 'rows'}
         and snapshot['window'] == _WINDOW and type(snapshot['count']) is int
         and isinstance(snapshot['rows'], list) and len(snapshot['rows']) == snapshot['count'],
         'invalid observer snapshot')
    observed, band = _counts(), _counts()
    groups = dict(warm=[], cold=[], partial=[])
    previous = ''
    for row in snapshot['rows']:
        need(isinstance(row, list) and len(row) == len(_FIELDS)
             and all(v in (None, 'invalid') or _number(v) for v in row[:-1])
             and row[-1] in (*_FINISH, None, 'invalid'), 'invalid projected observation')
        key = repr(row)
        need(previous <= key, 'unordered observer snapshot')
        previous = key
        total, read, reused, _, _ = row
        native = _native(total, read, reused)
        _count(observed, row, native)
        if _number(total) and 240000 <= total <= 262144:
            _count(band, row, native)
            if native == 'reconciled':
                group = 'warm' if reused >= 220000 else 'cold' if reused == 0 else 'partial'
                groups[group].append(row)

    results = {name: _group(rows) for name, rows in groups.items()}
    warm, cold = results['warm'], results['cold']
    coverage = warm['rows'] / band['rows'] if band['rows'] else None
    w = warm['normal_median_first_engine_token_s']
    c = cold['normal_median_first_engine_token_s']
    ratio = c / w if w and c is not None else None
    if ratio is not None and not isfinite(ratio):
        ratio = None
    screen = (min(warm['normal'], cold['normal']) >= 6 and coverage >= .8
              and ratio is not None and ratio >= 2)
    return dict(sha256=sha256(raw).hexdigest(), observed=observed, band=band, **results,
                warm_coverage=coverage, cold_over_warm=ratio, screen=screen)
