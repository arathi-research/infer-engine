import json
from pathlib import Path
import tempfile
import unittest

from observe import database
from research import publish, scan
from test_astra_epochs import ledger, save
from test_campaigns import demo


class ResearchTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = database(self.root / 'index')
        self.addCleanup(self.db.close)

    def test_completion_after_first_scan_and_repeated_scan(self):
        root = self.root / 'epoch28-new'
        root.mkdir()
        batch = {'event': 'batch', 'arm': 'B', 'batch': 2,
                 'summary': {'solved': 15, 'tasks': 16, 'private': 'canary'}}
        ledger(root, [batch])
        save(root, 'decision.json', {'restored': True, 'order_signal': False})
        self.assertEqual(scan(self.db, self.root)[0], [])
        ledger(root, [batch, {'event': 'restored'}])
        rows, _, _ = scan(self.db, self.root)
        self.assertEqual([(r['Epoch'], r['Quality passed']) for r in rows], [(28, 15)])
        self.assertNotIn('canary', json.dumps(rows))
        self.assertEqual(scan(self.db, self.root), (rows, 0, 0))
        ledger(root, [batch, {'event': 'restored'}, {'event': 'return-blocked'}])
        self.assertEqual(scan(self.db, self.root, refresh=True)[0], [])

    def test_symlink_and_incomplete_sibling_do_not_hide_bracket(self):
        root = self.root / 'campaign-ok'
        root.mkdir()
        demo(root)
        (self.root / 'campaign-duplicate').symlink_to(root)
        (self.root / 'campaign-pending').mkdir()
        rows, _, _ = scan(self.db, self.root)
        self.assertEqual([(r['Arm'], r['Decision']) for r in rows],
                         [(arm, 'Recorded fail') for arm in ('A1', 'B', 'A2')])

    def test_guarded_epoch_rejects_mismatched_arm(self):
        root = self.root / 'deep256-20260101T000000Z/epoch3-20260101T010000Z/guarded-1234'
        save(root, 'restored.json', {'boot': 'private', 'unit': 'private', 'invocation': 'private'})
        save(root, 'decision.json', {'valid': True, 'passed': False})
        for name in ('001-stock1', '002-half', '003-stock2'):
            save(root, name + '/result.json', {'arm': name, 'safety_ok': True, 'valid': True,
                 'summary': {'continuation_240k_decode_tps': 300, 'cold_128k_ttft_s': 35}})
        rows, _, _ = scan(self.db, self.root)
        self.assertEqual([r['Decode (tok/s)'] for r in rows], [300, 300, 300])
        self.assertNotIn('TTFT (s)', rows[0])
        self.assertNotIn('private', json.dumps(rows))
        save(root, '002-half/result.json', {'arm': '001-stock1'})
        self.assertEqual(scan(self.db, self.root, refresh=True)[0], [])

    def test_unchanged_snapshot_is_not_reprovisioned(self):
        target = self.root / 'research.json'
        publish(target, {'version': 1})
        before = target.stat()
        publish(target, {'version': 1})
        self.assertEqual(target.stat().st_ino, before.st_ino)
        publish(target, {'version': 2})
        self.assertEqual(json.loads(target.read_text()), {'version': 2})
        self.assertEqual(target.stat().st_mode & 0o077, 0)
