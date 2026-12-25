"""Import the metadata projection of OMP stats into a private trace database."""

from contextlib import closing
from hashlib import sha256
import os
from pathlib import Path
import sqlite3
import stat
import time


RETENTION_MS = 30 * 24 * 60 * 60 * 1000

_MODELS = frozenset({
    'gpt-6-astra', 'gpt-6-luna', 'gpt-6.1-sol', 'gpt-6.1-terra',
    'gpt-6.2-astra', 'gpt-6.2-sol', 'gpt-6.3-astra',
    'qwen3-30b-a3b', 'qwen3.8-flash-next-coder-iq1_m', 'qwen3.8-flash-next-iq3_xxs',
    'qwen3.8-flash-next-q2_0',
    'qwen4-35b-a3b', 'qwen4-35b-a3b-256k',
    'qwen4-strata', 'qwen4-strata-2x128k', 'qwen4-strata-4x128k', 'qwen4-strata-256k',
})
_MODEL_ALIASES = {
    'Qwen3-30B-A3B': 'qwen3-30b-a3b',
    'Qwen4-35B-A3B': 'qwen4-35b-a3b',
    'qwen4-256k': 'qwen4-strata-256k',
    'qwen4-coder': 'qwen4-strata-4x128k',
    'qwen4-duo': 'qwen4-strata-2x128k',
    'qwen4-solo': 'qwen4-strata',
    'qwen4-fallback': 'qwen4-35b-a3b',
    'qwen4-fallback-256k': 'qwen4-35b-a3b-256k',
}
_TOOLS = frozenset({
    'ask', 'ast_edit', 'bash', 'debug', 'edit', 'eval', 'glob', 'grep', 'lsp',
    'read', 'task', 'todo', 'wait', 'web_search', 'write',
})


def model_label(raw):
    return raw if raw in _MODELS else _MODEL_ALIASES.get(raw, 'other')


def tool_label(raw):
    return raw if raw in _TOOLS else 'other'


def _id(kind, *parts):
    return sha256('\0'.join((kind, *parts)).encode('utf-8')).hexdigest()


def agent_id(session_file):
    return _id('agent', os.fspath(session_file))


def turn_id(session_file, entry_id):
    return _id('turn', os.fspath(session_file), entry_id)


def tool_id(session_file, tool_call_id):
    return _id('tool', os.fspath(session_file), tool_call_id)


def agent_lineage(session_file):
    """Yield (id, root, parent) from the root to this agent, without opening files."""
    path = os.fspath(session_file)
    marker = '/agent/sessions/'
    start = path.find(marker)
    if start == -1:
        marker = '/sessions/'
        start = path.find(marker)
    parent = root = None
    if start != -1 and path.endswith('.jsonl'):
        # Skip the project. Each following directory is the stem of its sibling session file.
        project_end = path.find('/', start + len(marker))
        if project_end != -1:
            end = path.find('/', project_end + 1)
            while end != -1:
                current = agent_id(path[:end] + '.jsonl')
                root = root or current
                yield current, root, parent
                parent = current
                end = path.find('/', end + 1)
    current = agent_id(path)
    yield current, root or current, parent


_SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY NOT NULL,
    root TEXT NOT NULL REFERENCES agents(id),
    parent TEXT REFERENCES agents(id)
);
CREATE INDEX IF NOT EXISTS agents_root ON agents(root);
CREATE INDEX IF NOT EXISTS agents_parent ON agents(parent);
CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY NOT NULL,
    agent TEXT NOT NULL REFERENCES agents(id),
    ts INTEGER NOT NULL,
    model TEXT NOT NULL,
    input INTEGER NOT NULL,
    output INTEGER NOT NULL,
    cache_read INTEGER NOT NULL,
    cache_write INTEGER NOT NULL,
    ms REAL,
    ttft REAL,
    failed INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_ts ON turns(ts);
CREATE INDEX IF NOT EXISTS turns_agent_ts ON turns(agent, ts);
CREATE TABLE IF NOT EXISTS tools (
    id TEXT PRIMARY KEY NOT NULL,
    agent TEXT NOT NULL REFERENCES agents(id),
    ts INTEGER NOT NULL,
    name TEXT NOT NULL,
    failed INTEGER
);
CREATE INDEX IF NOT EXISTS tools_ts ON tools(ts);
CREATE INDEX IF NOT EXISTS tools_agent_ts ON tools(agent, ts);
"""


def connect(state: Path) -> sqlite3.Connection:
    """Open the standalone trace store, with private directory and database permissions."""
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    directory = os.open(state, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fchmod(directory, 0o700)
        fd = os.open('traces.sqlite', os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                     0o600, dir_fd=directory)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError('trace database must be a private regular file')
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
    finally:
        os.close(directory)
    db = sqlite3.connect(state / 'traces.sqlite')
    try:
        db.execute('PRAGMA journal_mode = WAL')
        db.execute('PRAGMA secure_delete = ON')
        db.execute('PRAGMA foreign_keys = ON')
        db.executescript(_SCHEMA)
    except BaseException:
        db.close()
        raise
    return db


_AGENT_UPSERT = """
INSERT INTO agents(id, root, parent) VALUES (?, ?, ?)
ON CONFLICT(id) DO UPDATE SET root = excluded.root, parent = excluded.parent
WHERE (agents.root, agents.parent) IS NOT (excluded.root, excluded.parent)
"""

_TURN_SELECT = """
SELECT session_file, entry_id, timestamp, model,
       CAST(input_tokens AS INTEGER), CAST(output_tokens AS INTEGER),
       CAST(cache_read_tokens AS INTEGER), CAST(cache_write_tokens AS INTEGER),
       CASE WHEN duration BETWEEN 0 AND 9223372036854775807 THEN duration END,
       CASE WHEN ttft BETWEEN 0 AND 9223372036854775807 THEN ttft END,
       stop_reason IN ('error', 'aborted')
FROM messages WHERE timestamp BETWEEN ? AND ? AND purpose IS NULL
"""

_TURN_UPSERT = """
INSERT INTO turns(id, agent, ts, model, input, output, cache_read, cache_write, ms, ttft, failed)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET
    agent = excluded.agent, ts = excluded.ts, model = excluded.model,
    input = excluded.input, output = excluded.output, cache_read = excluded.cache_read,
    cache_write = excluded.cache_write, ms = excluded.ms, ttft = excluded.ttft,
    failed = excluded.failed
WHERE (turns.agent, turns.ts, turns.model, turns.input, turns.output, turns.cache_read,
       turns.cache_write, turns.ms, turns.ttft, turns.failed)
   IS NOT (excluded.agent, excluded.ts, excluded.model, excluded.input, excluded.output,
           excluded.cache_read, excluded.cache_write, excluded.ms, excluded.ttft, excluded.failed)
"""

_TOOL_SELECT = """
SELECT session_file, tool_call_id, timestamp, tool_name,
       CASE is_error WHEN 0 THEN 0 WHEN 1 THEN 1 END
FROM tool_calls WHERE timestamp BETWEEN ? AND ?
"""

_TOOL_UPSERT = """
INSERT INTO tools(id, agent, ts, name, failed) VALUES (?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET
    agent = excluded.agent, ts = excluded.ts, name = excluded.name,
    failed = coalesce(excluded.failed, tools.failed)
WHERE (tools.agent, tools.ts, tools.name, tools.failed)
   IS NOT (excluded.agent, excluded.ts, excluded.name, coalesce(excluded.failed, tools.failed))
"""

_PRUNE_AGENTS = """
WITH RECURSIVE keep(id) AS (
    SELECT agent FROM turns
    UNION SELECT agent FROM tools
    UNION SELECT parent FROM agents JOIN keep ON agents.id = keep.id WHERE parent IS NOT NULL
)
DELETE FROM agents WHERE id NOT IN (SELECT id FROM keep)
"""


def _clock_ms():
    return time.time_ns() // 1_000_000


def prune(db: sqlite3.Connection, *, now_ms: int | None = None) -> None:
    """Expire old trace rows and unused agent branches in the caller's transaction."""
    cutoff = (now_ms if now_ms is not None else _clock_ms()) - RETENTION_MS
    db.execute('DELETE FROM turns WHERE ts < ?', (cutoff,))
    db.execute('DELETE FROM tools WHERE ts < ?', (cutoff,))
    db.execute(_PRUNE_AGENTS)


def ingest(db: sqlite3.Connection, source: Path, *, now_ms: int | None = None) -> dict[str, int]:
    """Synchronize retained stats, returning inserted/updated row counts per table.

    Source rows have no update timestamp or durable change feed. Revisit the indexed
    retention window to catch updates to old rows (including late tool results) and
    rebuilds with new row IDs, but only write changed projections. A single WAL-aware
    read snapshot feeds one destination transaction. Missing source rows are not
    deletions: live hooks may have recorded rows not yet visible to stats.
    """
    if now_ms is None:
        now_ms = _clock_ms()
    cutoff = now_ms - RETENTION_MS
    counts = dict.fromkeys(('agents', 'turns', 'tools'), 0)
    agents = {}

    def project(rows, make_id, label):
        for path, key, ts, raw_label, *metrics in rows:
            agent = agents.get(path)
            if agent is None:
                lineage = tuple(agent_lineage(path))
                counts['agents'] += db.executemany(_AGENT_UPSERT, lineage).rowcount
                agent = agents[path] = lineage[-1][0]
            yield (make_id(path, key), agent, ts, label(raw_label), *metrics)

    uri = source.absolute().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as stats, db:
        stats.execute('PRAGMA query_only = ON')
        stats.execute('BEGIN')
        # Serialize imports before taking the source snapshot, so an older reader
        # cannot override the results of a newer one.
        prune(db, now_ms=now_ms)
        turn_rows = stats.execute(_TURN_SELECT, (cutoff, now_ms))
        counts['turns'] = db.executemany(_TURN_UPSERT, project(turn_rows, turn_id, model_label)).rowcount
        tool_rows = stats.execute(_TOOL_SELECT, (cutoff, now_ms))
        counts['tools'] = db.executemany(_TOOL_UPSERT, project(tool_rows, tool_id, tool_label)).rowcount
    return counts
