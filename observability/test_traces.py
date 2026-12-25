import hashlib
from pathlib import Path
import sqlite3
import stat
import tempfile
import unittest
from unittest.mock import patch

from traces import RETENTION_MS, agent_id, connect, ingest, prune, tool_id, turn_id


NOW = 1_800_000_000_000
ROOT = '/synthetic/.omp/agent/sessions/private-project/root-secret.jsonl'
CHILD = ROOT.removesuffix('.jsonl') + '/child-secret.jsonl'
LEAF = CHILD.removesuffix('.jsonl') + '/leaf-secret.jsonl'
OTHER = '/synthetic/.omp/agent/sessions/different-project/lone-root.jsonl'


class TraceImportTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.source = Path(directory.name) / 'source ?#%.sqlite'
        self.state = Path(directory.name) / 'traces'
        self.stats = sqlite3.connect(self.source)
        self.addCleanup(self.stats.close)
        self.stats.executescript('''
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_file TEXT NOT NULL, entry_id TEXT NOT NULL,
                folder TEXT NOT NULL, model TEXT NOT NULL, provider TEXT NOT NULL, api TEXT NOT NULL,
                timestamp INTEGER NOT NULL, duration INTEGER, ttft INTEGER, stop_reason TEXT NOT NULL,
                error_message TEXT, input_tokens INTEGER NOT NULL, output_tokens INTEGER NOT NULL,
                cache_read_tokens INTEGER NOT NULL, cache_write_tokens INTEGER NOT NULL, purpose TEXT,
                UNIQUE (session_file, entry_id)
            );
            CREATE INDEX idx_messages_timestamp_entry ON messages(timestamp, entry_id);
            CREATE TABLE tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_file TEXT NOT NULL, entry_id TEXT NOT NULL,
                tool_call_id TEXT NOT NULL, folder TEXT NOT NULL, tool_name TEXT NOT NULL, model TEXT NOT NULL,
                provider TEXT NOT NULL, timestamp INTEGER NOT NULL, calls_in_turn INTEGER NOT NULL,
                args_chars INTEGER NOT NULL, result_chars INTEGER, is_error INTEGER,
                UNIQUE (session_file, tool_call_id)
            );
            CREATE INDEX idx_tool_calls_timestamp_entry ON tool_calls(timestamp, entry_id);
            CREATE TABLE user_messages (prose TEXT);
            INSERT INTO user_messages VALUES ('secret prose must not be read');
        ''')
        self.db = connect(self.state)
        self.addCleanup(self.db.close)

    def turn(self, path, key, *, ts=NOW, model='gpt-6.2-sol', stop='stop', duration=75, ttft=16, purpose=None):
        self.stats.execute('''
            INSERT INTO messages(session_file, entry_id, folder, model, provider, api, timestamp, duration,
                ttft, stop_reason, error_message, input_tokens, output_tokens, cache_read_tokens,
                cache_write_tokens, purpose)
            VALUES (?, ?, 'secret-folder', ?, 'secret-provider', 'secret-api', ?, ?, ?, ?,
                'secret-error-text', 123, 34, 57, 8, ?)
        ''', (path, key, model, ts, duration, ttft, stop, purpose))

    def tool(self, path, key, *, ts=NOW, name='read', failed=None):
        self.stats.execute('''
            INSERT INTO tool_calls(session_file, entry_id, tool_call_id, folder, tool_name, model,
                provider, timestamp, calls_in_turn, args_chars, result_chars, is_error)
            VALUES (?, 'secret-tool-entry', ?, 'secret-folder', ?, 'secret-model', 'secret-provider', ?,
                2, 2000, 3000, ?)
        ''', (path, key, name, ts, failed))

    def sync(self, now_ms=NOW):
        return ingest(self.db, self.source, now_ms=now_ms)

    def test_metadata_backfill_and_ancestry(self):
        self.turn(ROOT, 'secret-root-entry', model='qwen4-coder')
        self.turn(LEAF, 'secret-leaf-entry', model='gpt-6.2-sol/private-alias',
                  stop='error', duration=None, ttft=None)
        self.turn(OTHER, 'secret-other-entry', model='qwen3.8-flash-next-coder-iq1_m', stop='aborted')
        self.turn(OTHER, 'secret-auxiliary-entry', purpose='compaction')
        self.tool(LEAF, 'secret-call-1', ts=NOW-1, failed=0)
        self.tool(LEAF, 'secret-call-2', name='read/private-tool', failed=1)
        self.stats.commit()

        open_sqlite = sqlite3.connect
        allowed_reads = {
            'messages': {'session_file', 'entry_id', 'timestamp', 'model', 'duration', 'ttft', 'stop_reason',
                         'input_tokens', 'output_tokens', 'cache_read_tokens', 'cache_write_tokens', 'purpose'},
            'tool_calls': {'session_file', 'tool_call_id', 'timestamp', 'tool_name', 'is_error'},
        }

        def restricted_source(*args, **kwargs):
            db = open_sqlite(*args, **kwargs)
            db.set_authorizer(lambda op, table, column, *_:
                              sqlite3.SQLITE_DENY if op == sqlite3.SQLITE_READ
                              and column not in allowed_reads.get(table, ()) else sqlite3.SQLITE_OK)
            return db

        with patch('traces.sqlite3.connect', side_effect=restricted_source):
            self.assertEqual(self.sync(), {'agents': 4, 'turns': 3, 'tools': 2})

        root, child, leaf, other = map(agent_id, (ROOT, CHILD, LEAF, OTHER))
        self.assertEqual(root, hashlib.sha256(f'agent\0{ROOT}'.encode()).hexdigest())
        self.assertEqual(set(self.db.execute('SELECT * FROM agents')), {
            (root, root, None), (child, root, root), (leaf, root, child), (other, other, None),
        })
        self.assertEqual(set(self.db.execute('SELECT * FROM turns')), {
            (turn_id(ROOT, 'secret-root-entry'), root, NOW, 'qwen4-strata-4x128k', 123, 34, 57, 8, 75.0, 16.0, 0),
            (turn_id(LEAF, 'secret-leaf-entry'), leaf, NOW, 'other', 123, 34, 57, 8, None, None, 1),
            (turn_id(OTHER, 'secret-other-entry'), other, NOW, 'qwen3.8-flash-next-coder-iq1_m',
             123, 34, 57, 8, 75.0, 16.0, 1),
        })
        call = hashlib.sha256(f'tool\0{LEAF}\0secret-call-1'.encode()).hexdigest()
        self.assertEqual(set(self.db.execute('SELECT * FROM tools')), {
            (call, leaf, NOW-1, 'read', 0), (tool_id(LEAF, 'secret-call-2'), leaf, NOW, 'other', 1),
        })
        dump = '\n'.join(self.db.iterdump())
        for private in ('synthetic', 'secret', 'private-project', '/private-'):
            self.assertNotIn(private, dump)

    def test_updates_on_replay_and_late_errors(self):
        ts = NOW - 28 * 24 * 60 * 60 * 1000
        self.turn(ROOT, 'same-entry', ts=ts)
        self.tool(ROOT, 'late-result', ts=ts)
        self.tool(ROOT, 'another-call')
        self.stats.commit()
        self.assertEqual(self.sync(), {'agents': 1, 'turns': 1, 'tools': 2})
        event = tool_id(ROOT, 'late-result')
        self.assertEqual(self.db.execute('SELECT failed FROM tools WHERE id = ?', (event,)).fetchone(), (None,))
        self.assertEqual(self.sync(), {'agents': 0, 'turns': 0, 'tools': 0})

        # Reindexing gets a new source row ID, but should update the same logical turn.
        self.stats.execute("DELETE FROM messages WHERE entry_id = 'same-entry'")
        self.turn(ROOT, 'same-entry', ts=ts, duration=100, stop='error')
        self.stats.execute("UPDATE tool_calls SET is_error = 1 WHERE tool_call_id = 'late-result'")
        self.turn(ROOT, 'late-old-event', ts=ts-500)
        self.stats.commit()
        self.assertEqual(self.sync(), {'agents': 0, 'turns': 2, 'tools': 1})
        self.assertEqual(set(self.db.execute('SELECT id, ts, ms, failed FROM turns')), {
            (turn_id(ROOT, 'same-entry'), ts, 100.0, 1), (turn_id(ROOT, 'late-old-event'), ts-500, 75.0, 0),
        })
        self.assertEqual(self.db.execute('SELECT failed FROM tools WHERE id = ?', (event,)).fetchone(), (1,))
        self.stats.execute("UPDATE tool_calls SET is_error = 0 WHERE tool_call_id = 'late-result'")
        self.stats.commit()
        self.assertEqual(self.sync(), {'agents': 0, 'turns': 0, 'tools': 1})
        self.assertEqual(self.db.execute('SELECT failed FROM tools WHERE id = ?', (event,)).fetchone(), (0,))

    def test_unresolved_import_preserves_live_status_and_rows(self):
        with self.db:
            self.db.execute('INSERT INTO agents VALUES (?, ?, NULL)', (agent_id(ROOT), agent_id(ROOT)))
            self.db.execute('INSERT INTO tools VALUES (?, ?, ?, ?, 1)', (tool_id(ROOT, 'result'), agent_id(ROOT), NOW, 'read'))
            self.db.execute('INSERT INTO tools VALUES (?, ?, ?, ?, 0)', (tool_id(ROOT, 'live-only'), agent_id(ROOT), NOW, 'bash'))
        self.tool(ROOT, 'result', failed=None)
        self.stats.commit()
        self.assertEqual(self.sync(), {'agents': 0, 'turns': 0, 'tools': 0})
        self.assertEqual(set(self.db.execute('SELECT id, failed FROM tools')), {
            (tool_id(ROOT, 'result'), 1), (tool_id(ROOT, 'live-only'), 0),
        })

    def test_retention_keeps_ancestors_of_live_descendants(self):
        cutoff = NOW - RETENTION_MS
        self.turn(ROOT, 'expired', ts=cutoff-1)
        self.turn(OTHER, 'at-cutoff', ts=cutoff)
        self.tool(CHILD, 'at-cutoff', ts=cutoff, failed=0)
        self.tool(LEAF, 'recent', ts=NOW, failed=1)
        self.turn(LEAF, 'future', ts=NOW+1)
        self.stats.commit()
        self.assertEqual(self.sync(), {'agents': 4, 'turns': 1, 'tools': 2})
        self.assertEqual(self.sync(NOW+1), {'agents': 0, 'turns': 1, 'tools': 0})
        self.assertEqual(set(self.db.execute('SELECT id FROM turns')), {(turn_id(LEAF, 'future'),)})
        self.assertEqual(set(self.db.execute('SELECT id FROM tools')), {(tool_id(LEAF, 'recent'),)})
        self.assertEqual(set(self.db.execute('SELECT id FROM agents')), {(agent_id(path),) for path in (ROOT, CHILD, LEAF)})
        with self.db:
            prune(self.db, now_ms=NOW+RETENTION_MS+2)
        self.assertEqual(self.db.execute('SELECT * FROM agents').fetchall(), [])

    def test_db_is_private_and_import_reads_committed_wal(self):
        self.assertEqual(stat.S_IMODE(self.state.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((self.state / 'traces.sqlite').stat().st_mode), 0o600)
        self.assertEqual(self.stats.execute('PRAGMA journal_mode = WAL').fetchone(), ('wal',))
        self.stats.execute('PRAGMA wal_autocheckpoint = 0')
        self.stats.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchall()
        self.turn(ROOT, 'wal-turn')
        self.assertEqual(self.sync(), {'agents': 0, 'turns': 0, 'tools': 0})
        self.stats.commit()
        self.assertEqual(self.sync(), {'agents': 1, 'turns': 1, 'tools': 0})

    def test_broken_source_does_not_partially_import_or_expire(self):
        self.turn(ROOT, 'entry')
        self.stats.commit()
        self.sync()
        then = NOW+RETENTION_MS+1
        self.turn(OTHER, 'new-entry', ts=then)
        self.stats.execute('DROP TABLE tool_calls')
        self.stats.commit()
        with self.assertRaises(sqlite3.OperationalError):
            self.sync(then)
        self.assertEqual(self.db.execute('SELECT id, ts FROM turns').fetchall(), [(turn_id(ROOT, 'entry'), NOW)])
        self.assertEqual(self.db.execute('SELECT id FROM agents').fetchall(), [(agent_id(ROOT),)])


if __name__ == '__main__':
    unittest.main()
