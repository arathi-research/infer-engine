from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from deep256_field_reuse import freeze, study
from deep256_panel import Invalid


START = datetime(2026, 12, 22, 1, 48, 39, tzinfo=timezone.utc).timestamp()
END = datetime(2026, 12, 29, 1, 48, 39, tzinfo=timezone.utc).timestamp()


def turn(total=240000, reused=220000, first=1, finish='stop'):
    return dict(prompt_total=total, prompt_read=total-reused, reused=reused,
                first_engine_token_s=first, finish=finish)


class FieldReuse(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Path(tmp.name)/'observer ?#.sqlite'
        self.file = Path(tmp.name)/'snapshot.json'
        self.conn = sqlite3.connect(self.db)
        self.addCleanup(self.conn.close)
        self.conn.execute('CREATE TABLE requests(key TEXT PRIMARY KEY, started REAL, data TEXT)')

    def add(self, row, when=START + 1):
        with self.conn:
            key = 'private-key-' + str(self.conn.total_changes)
            data = row if isinstance(row, str) else json.dumps(row)
            self.conn.execute('INSERT INTO requests VALUES(?,?,?)', (key, when, data))

    def result(self):
        freeze(self.db, self.file)
        return study(self.file)

    def test_closed_open_private_projection(self):
        for i, when in enumerate((START-.25, START, END-.25, END)):
            self.add(dict(turn(first=i), extra='private-extra'), when)
        digest = freeze(self.db, self.file)
        raw = self.file.read_bytes()
        self.assertEqual(self.file.stat().st_mode & 0o777, 0o600)
        self.assertNotIn(b'private-', raw)
        self.assertEqual(json.loads(raw)['rows'], [[240000, 20000, 220000, i, 'stop'] for i in (1, 2)])
        self.assertEqual(digest, sha256(raw).hexdigest())
        self.assertEqual(study(self.file)['sha256'], digest)
        self.add(turn())
        with self.assertRaises(FileExistsError):
            freeze(self.db, self.file)
        self.assertEqual(self.file.read_bytes(), raw)

    def test_band_failures_missing_and_native_reconciliation(self):
        self.add(turn(239999))
        self.add(turn(262145))
        self.add('not JSON')
        self.add(turn(262144, 262144, 0, 'tool_calls'))
        self.add(turn(first=None, finish='cancelled'))
        self.add(turn(finish='length'))
        self.add(turn(finish='error'))
        self.add(turn(reused=219999))
        self.add(turn(reused=0, finish=None))
        self.add(dict(turn(), prompt_read=None))
        self.add(dict(turn(), prompt_read=19999))
        self.add(dict(turn(), reused=True))
        r = self.result()
        self.assertEqual((r['observed']['rows'], r['observed']['invalid']), (12, 3))
        self.assertEqual(r['band']['native'], dict(reconciled=6, unreconciled=1, invalid=1, missing=1))
        self.assertEqual(r['band']['missing'], 3)
        self.assertEqual(r['band']['missing_fields']['first_engine_token_s'], 1)
        self.assertEqual(r['band']['finish'], dict(stop=4, tool_calls=1, length=1, cancelled=1,
                                                    error=1, missing=1, invalid=0))
        self.assertEqual(r['warm_coverage'], 4/9)
        self.assertEqual((r['warm']['normal'], r['warm']['prompt_read']), (1, 60000))
        self.assertEqual(r['warm']['normal_median_first_engine_token_s'], 0)
        self.assertEqual((r['partial']['rows'], r['cold']['normal']), (1, 0))
        self.assertIsNone(r['cold_over_warm'])
        self.assertFalse(r['screen'])

    def test_exact_gates_and_non_normal_coverage(self):
        for i in range(24):
            self.add(turn(first=i // 3, finish='tool_calls' if i < 6 else 'error'))
        for i in range(6):
            self.add(turn(reused=0, first=1))
        r = self.result()
        self.assertEqual(r['warm_coverage'], .8)
        self.assertEqual(r['cold_over_warm'], 2)
        self.assertTrue(r['screen'])
        self.add(dict(turn(), reused=None))
        other = self.file.with_name('extended.json')
        freeze(self.db, other)
        self.assertFalse(study(other)['screen'])

    def test_insufficient_normals_then_small_difference(self):
        for i in range(24):
            self.add(turn(first=1 if i < 5 else None))
        for i in range(6):
            self.add(turn(reused=0, first=2))
        r = self.result()
        self.assertEqual((r['warm']['normal'], r['cold_over_warm']), (5, 2))
        self.assertFalse(r['screen'])
        for i in range(6):
            self.add(turn(first=2))
        other = self.file.with_name('extended.json')
        freeze(self.db, other)
        r = study(other)
        self.assertEqual(r['cold_over_warm'], 1)
        self.assertFalse(r['screen'])

    def test_empty_and_malformed_snapshots(self):
        self.assertIsNone(self.result()['warm_coverage'])
        original = json.loads(self.file.read_bytes())
        for patch in (dict(window=[0, 1]), dict(count=1), dict(extra=1),
                      dict(count=1, rows=[[240000, 20000, 220000, True, 'stop']]),
                      dict(count=1, rows=[[240000, 20000, 220000, 1, 'unknown']])):
            with self.subTest(patch=patch), self.assertRaises(Invalid):
                self.file.write_text(json.dumps({**original, **patch}))
                study(self.file)
