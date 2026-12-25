import json
from pathlib import Path
import tempfile
import unittest

from astra_epochs import read_epoch


def save(root, path, value):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value), encoding='utf-8')


def ledger(root, entries):
    (root / 'ledger.jsonl').write_text(''.join(json.dumps(e) + '\n' for e in entries), encoding='utf-8')


class EpochReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.parent = Path(self.tmp.name)

    def root(self, name='epoch42-synthetic'):
        root = self.parent / name
        root.mkdir()
        return root

    def test_requires_restoration_and_completed_decision(self):
        root = self.root()
        entry = {'event': 'batch', 'arm': 'A1', 'batch': 1, 'summary': {'solved': 3}}
        ledger(root, [entry])
        save(root, 'decision.json', {'restored': True, 'order_signal': True})
        self.assertEqual(read_epoch(root), [])
        ledger(root, [entry, {'event': 'restored'}])
        (root / 'decision.json').unlink()
        self.assertEqual(read_epoch(root), [])
        save(root, 'decision.json', {'restored': True, 'order_signal': True})
        rows = read_epoch(root)
        self.assertEqual(rows[0]['Decision'], 'Order signal')
        self.assertEqual(rows[0]['Quality passed'], 3)

    def test_ledger_batch_uses_only_aggregate_fields(self):
        root = self.root()
        ledger(root, [{'event': 'batch', 'arm': 'B', 'batch': 2,
                       'summary': {'solved': 14, 'tasks': 16, 'seconds': 25.0,
                                   'private': 'canary', 'retries': -1}},
                      {'event': 'restored', 'owner': 'canary'}])
        save(root, 'decision.json', {'restored': True, 'order_signal': False})
        rows = read_epoch(root)
        self.assertEqual(rows[0]['Quality total'], 16)
        self.assertEqual(rows[0]['Decision'], 'No order signal')
        self.assertNotIn('Retries', rows[0])
        self.assertNotIn('canary', json.dumps(rows))

    def test_completed_retry_schema_does_not_invent_a_verdict(self):
        root = self.root()
        ledger(root, [{'event': 'measured', 'arm': '002-targeted',
                       'summary': {'solved': 14, 'tasks': 16, 'retry_s': 3.5}},
                      {'event': 'restored'}])
        save(root, 'decision.json', {'restored': True, 'comparisons': {
            'targeted': [], 'rescue': [], 'reviewer_increment': []}})
        rows = read_epoch(root)
        self.assertEqual(rows[0]['Retry (s)'], 3.5)
        self.assertNotIn('Decision', rows[0])

    def test_trace_distinguishes_matching_drafts_from_verifier_split(self):
        root = self.root()
        ledger(root, [{'event': 'restored'}])
        save(root, 'decision.json', {'restored': True, 'order_signal': True, 'split': {
            'late': {'draft': None, 'verifier': {'round': 6, 'slot': 3, 'raw': 'canary'}}}})
        row, = read_epoch(root)
        self.assertEqual(row['Decision'], 'Traced diagnostic')
        self.assertEqual(row['Draft split'], 'Match through R6')
        self.assertEqual(row['Verifier split'], 'R6 / slot 3')
        self.assertNotIn('canary', json.dumps(row))

    def test_unknown_stopped_run_is_not_inferred_blocked(self):
        root = self.root('epoch18-unknown')
        ledger(root, [{'event': 'measured', 'arm': '001-direct', 'summary': {'solved': 2}}, {'event': 'restored'}])
        self.assertEqual(read_epoch(root), [])

    def test_repeated_control_is_not_a_candidate_verdict(self):
        root = self.root()
        ledger(root, [{'event': 'measured', 'arm': '001-stock', 'summary': {'direct': {'solved': 7}}},
                      {'event': 'measured', 'arm': '002-selective', 'summary': {'direct': {'solved': 7}}},
                      {'event': 'restored'}])
        for arm in ('001-stock', '002-selective'):
            save(root, f'comparison/{arm}/result.json', {'long': {'median_tps': 312}})
        save(root, 'decision.json', {'restored': True, 'selective_first': {'passed': False},
                                      'selective_second': {'passed': True}, 'fused': {'passed': False}})
        rows = read_epoch(root)
        self.assertNotIn('Decision', rows[0])
        self.assertEqual(rows[1]['Decision'], 'Recorded fail')
        self.assertEqual(rows[1]['Decode (tok/s)'], 312)

    def test_symlinked_receipt_and_torn_ledger_fail_closed(self):
        root = self.root()
        save(root, 'decision.json', {'restored': True, 'order_signal': True})
        (root / 'ledger.jsonl').symlink_to(root / 'decision.json')
        self.assertEqual(read_epoch(root), [])
        (root / 'ledger.jsonl').unlink()
        (root / 'ledger.jsonl').write_text('{"event":"restored"}', encoding='utf-8')
        self.assertEqual(read_epoch(root), [])


if __name__ == '__main__':
    unittest.main()
