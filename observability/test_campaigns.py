import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from campaigns import import_run


def _save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding='utf-8')


def demo(root: Path):
    """Create a completed, entirely synthetic deep256 run in an empty root."""
    _save(root / 'decision.json', {'reason': 'complete', 'restored': True,
                                  'seconds': 1, 'work': 'synthetic',
                                  'decisions': {'wave164': {'valid': True, 'passed': False}}})
    for i, arm in enumerate(('A1', 'B', 'A2'), 1):
        base = root / 'synthetic' / 'round-1' / f'{i:03}-wave164-{arm}'
        _save(base / 'result.json', {
            'arm': f'{i:03}-wave164-{arm}', 'valid': True, 'safety_ok': True,
            'summary': {'correct': True, 'passed_cases': 164, 'total_cases': 164,
                        'solved': 6, 'code_decode_tps': 160 + i,
                        'cold_128k_ttft_s': 2.0, 'cached_ttft_s': 0.1,
                        'continuation_240k_wall_s': 10.0},
            'metrics': {'code_decode_tps': [160 + i] * 6},
            'gpu_free_min_mib': 2048,
        })
        _save(base / 'safety.json', {'gpu_free_min_mib': 2048, 'error': None})


class CampaignTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'run'
        self.root.mkdir()
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.execute('CREATE TABLE campaigns(run TEXT PRIMARY KEY, rows TEXT NOT NULL)')

    def rows(self):
        import_run(self.db, self.root)
        records = self.db.execute('SELECT rows FROM campaigns').fetchall()
        self.assertEqual(len(records), 1)
        return json.loads(records[0][0])

    def phase(self):
        ledger = []
        for arm in ('A1', 'B', 'A2'):
            path = self.root / 'comparison' / (arm + '.json')
            _save(path, {'stage': 'complete', 'summary': {'correct': True, 'decode_tps': 42},
                         'invocation': 'secret-canary'})
            ledger.append({'receipt': 'comparison/' + arm + '.json',
                           'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                           'summary': {'decode_tps': 999}, 'error': 'secret-canary'})
        (self.root / 'ledger.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in ledger))
        _save(self.root / 'comparison' / 'decision.json', {
            'passed': True, 'control': 'control', 'candidate': 'candidate',
            'rows': [{'arm': name, 'summary': {'correct': True, 'decode_tps': 42}}
                     for name in ('control', 'candidate', 'control')]})

    def test_demo_and_reimport_invalidates(self):
        demo(self.root)
        rows = self.rows()
        self.assertEqual([r['Arm'] for r in rows], ['A1', 'B', 'A2'])
        self.assertEqual(rows[1]['Decision'], 'Recorded fail')
        self.assertEqual(rows[1]['Code decode (tok/s) samples'], 6)
        (self.root / 'synthetic/round-1/002-wave164-B/result.json').unlink()
        self.assertEqual(self.rows(), [{'Status': 'Incomplete'}])

    def test_verified_phase_and_digest_change(self):
        self.phase()
        rows = self.rows()
        self.assertEqual(rows[0]['Decode (tok/s)'], 42)
        self.assertEqual(rows[1]['Decision'], 'Recorded pass')
        self.assertNotIn('secret-canary', json.dumps(rows))
        (self.root / 'comparison/B.json').write_text('{}')
        self.assertEqual(self.rows(), [{'Status': 'Unverified'}])

    def test_missing_control_and_partial_journal(self):
        self.phase()
        ledger = self.root / 'ledger.jsonl'
        lines = ledger.read_text().splitlines(keepends=True)
        ledger.write_text(''.join(lines[:2]))
        self.assertEqual(self.rows(), [{'Status': 'Incomplete'}])
        ledger.write_text(''.join(lines)[:-1])
        self.assertEqual(self.rows(), [{'Status': 'Incomplete'}])

    def test_escape_and_symlink(self):
        self.phase()
        ledger = self.root / 'ledger.jsonl'
        entries = [json.loads(x) for x in ledger.read_text().splitlines()]
        entries[0]['receipt'] = '../private.json'
        ledger.write_text(''.join(json.dumps(x) + '\n' for x in entries))
        self.assertEqual(self.rows(), [{'Status': 'Invalid'}])
        self.phase()
        receipt = self.root / 'comparison/A1.json'
        receipt.unlink()
        receipt.symlink_to(self.root / 'comparison/B.json')
        self.assertEqual(self.rows(), [{'Status': 'Invalid'}])

    def test_standard_campaign_events_and_hyphenated_tags(self):
        demo(self.root)
        import shutil
        source = self.root / 'synthetic/round-1'
        target = self.root / 'campaign-123'
        target.mkdir()
        for i, arm in enumerate(('A1', 'B', 'A2'), 1):
            name = f'{i:03}-wave-164-{arm}'
            shutil.copytree(source / f'{i:03}-wave164-{arm}', target / name)
            result = target / name / 'result.json'
            doc = json.loads(result.read_text())
            doc['arm'] = name
            _save(result, doc)
        _save(target / 'wave-164-decision.json', {'valid': True, 'passed': True})
        (self.root / 'decision.json').unlink()
        (self.root / 'ledger.jsonl').write_text(
            '{"event":"decision","arm":"wave-164"}\n{"event":"restored"}\n')
        rows = self.rows()
        self.assertEqual([row['Decision'] for row in rows], ['Recorded pass'] * 3)
        (self.root / 'ledger.jsonl').write_text(
            '{"event":"decision","arm":"wave-164"}\n{"event":"return-blocked"}\n')
        self.assertEqual(self.rows(), [{'Status': 'Failed recovery'}])

    def test_swapped_phase_receipts_with_valid_digests(self):
        self.phase()
        for arm, name in (('A1', 'candidate'), ('B', 'control'), ('A2', 'control')):
            path = self.root / 'comparison' / (arm + '.json')
            doc = json.loads(path.read_text())
            doc['arm'] = name
            _save(path, doc)
        ledger = self.root / 'ledger.jsonl'
        entries = [json.loads(line) for line in ledger.read_text().splitlines()]
        for entry in entries:
            entry['sha256'] = hashlib.sha256((self.root / entry['receipt']).read_bytes()).hexdigest()
        ledger.write_text(''.join(json.dumps(entry) + '\n' for entry in entries))
        self.assertEqual(self.rows(), [{'Status': 'Unverified'}])

    def test_single_decision_not_reused_for_another_round(self):
        demo(self.root)
        import shutil
        shutil.copytree(self.root / 'synthetic/round-1', self.root / 'synthetic/round-2')
        rows = self.rows()
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(row['Decision'] == 'Unverified decision' for row in rows))

    def test_swapped_arms_are_unverified(self):
        demo(self.root)
        path = self.root / 'synthetic/round-1/002-wave164-B/result.json'
        doc = json.loads(path.read_text())
        doc['arm'] = '001-wave164-A1'
        _save(path, doc)
        self.assertEqual(self.rows(), [{'Status': 'Unverified'}])

    def test_failed_recovery_and_safety(self):
        demo(self.root)
        _save(self.root / 'decision.json', {'work': 'synthetic', 'restored': False, 'decisions': {}})
        self.assertEqual(self.rows(), [{'Status': 'Failed recovery'}])
        demo(self.root)
        _save(self.root / 'synthetic/round-1/002-wave164-B/safety.json',
              {'error': 'private error text', 'gpu_free_min_mib': 100})
        rows = self.rows()
        self.assertTrue(all(r['Decision'] == 'Blocked' for r in rows))
        self.assertNotIn('private error text', json.dumps(rows))

    def test_work_escape_and_hostile_values(self):
        demo(self.root)
        decision = self.root / 'decision.json'
        doc = json.loads(decision.read_text())
        doc['work'] = '../secret-canary'
        _save(decision, doc)
        self.assertEqual(self.rows(), [{'Status': 'Invalid'}])
        demo(self.root)
        result = self.root / 'synthetic/round-1/002-wave164-B/result.json'
        doc = json.loads(result.read_text())
        doc['summary']['code_decode_tps'] = '<script>secret-canary</script>'
        doc['invocation'] = 'secret-canary'
        _save(result, doc)
        rows = self.rows()
        self.assertIsNone(rows[1]['Code decode (tok/s)'])
        self.assertNotIn('secret-canary', json.dumps(rows))

    def test_caller_transaction(self):
        demo(self.root)
        self.rows()
        self.db.rollback()
        self.assertEqual(self.db.execute('SELECT count(*) FROM campaigns').fetchone()[0], 0)


if __name__ == '__main__':
    unittest.main()
