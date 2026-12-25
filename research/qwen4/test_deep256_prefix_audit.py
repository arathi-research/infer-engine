"""Portable evidence checks, without a tokenizer or GPU."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import deep256_prefix_audit as audit
import run_deep256_repairs as repair_runner
from deep256_panel import Invalid, digest
from test_deep256_prefix_gate import arm


def row(name, cached):
    call = dict(role='writer', prompt=digest(name), answer=digest('answer'), end='stop', cap=768,
                n=5000, out=10, cached=cached)
    return dict(name=name, calls=[call], checks=[dict(ok=True, reason='')])


class HistoricalPaths(unittest.TestCase):
    def test_runner_imports_without_deployment_environment(self):
        env = os.environ.copy()
        env.pop('INFER_DATA_DIR', None)
        subprocess.run([sys.executable, '-B', '-c', 'import run_deep256_repairs'],
                       cwd=Path(__file__).resolve().parent, env=env, check=True)

    def test_missing_paths_fail_closed(self):
        names = ('DEEP256_PREFIX_AUDIT_PRIOR', 'DEEP256_REPAIRS_PARENT',
                 'DEEP256_REPAIRS_REFERENCE', 'DEEP256_REPAIRS_SELECTIVE')
        with patch.dict(os.environ, {name: '' for name in names}):
            with self.assertRaisesRegex(SystemExit, names[0]):
                audit.history()
            for name in names[1:]:
                with self.subTest(name=name), self.assertRaisesRegex(SystemExit, name):
                    repair_runner.required_path(name)

    def test_audit_rejects_changed_receipt_at_supplied_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp)/'comparison'/'A1'/'result.json'
            receipt.parent.mkdir(parents=True)
            receipt.write_text('{}')
            with patch.dict(os.environ, {'DEEP256_PREFIX_AUDIT_PRIOR': tmp}):
                with self.assertRaisesRegex(Invalid, 'receipt drift'):
                    audit.history()


class HiddenEvidence(unittest.TestCase):
    def setUp(self):
        self.arms = [arm(), arm(.8, 32768), arm()]
        self.history = {}
        self.name = next(iter(audit.hidden.CASES))
        for key, sample in zip(audit.RECEIPTS, self.arms, strict=True):
            cached = 3000 if key == 'B' else 0
            names = list(audit.hidden.CASES) + [str(i) for i in range(12)]
            sample['repairs']['rows'] = [row(name, cached) for name in names]
            sample['repairs']['summary'].update(solved=16, verified_per_hour=100 if cached else 50)
            sample['holdouts'] = {name: [dict(answer=digest('answer'), ok=True)] for name in audit.hidden.CASES}
            self.history[key] = {self.name + ':writer': [digest(self.name), digest('answer')]}
            rows = [row(name, cached) for name, *_ in audit.transfer.PROBLEMS]
            sample['transfer'] = dict(rows=rows, signature=audit.workload._signature(rows),
                                      summary=dict(seconds=5 if cached else 10))

    def grade(self):
        return audit.decide(self.arms, self.history)

    def test_hash_without_original_prompt_does_not_cover_history(self):
        self.assertTrue(self.grade()['passed'])
        self.history['B'][self.name + ':writer'][0] = digest('other')
        result = self.grade()
        self.assertEqual(result['metrics']['historical_matches'][1], {})
        self.assertIn('incomplete historical coverage: B', result['reasons'])

    def test_hidden_regression_and_misattribution(self):
        evidence = self.arms[1]['holdouts'][self.name][0]
        evidence['ok'] = False
        result = self.grade()
        self.assertEqual(result['metrics']['joint_solved'], [16, 15, 16])
        self.assertIn('joint solve loss', result['reasons'])
        evidence['answer'] = digest('different')
        with self.assertRaises(Invalid):
            self.grade()

    def test_faster_transfer_does_not_hide_loss_or_missing_reuse(self):
        panel = self.arms[1]['transfer']
        panel['rows'][-1]['checks'][0]['ok'] = False
        panel['signature'] = audit.workload._signature(panel['rows'])
        panel['rows'][2]['calls'][0]['cached'] = 0
        result = self.grade()
        self.assertIn('transfer solve loss', result['reasons'])
        self.assertIn('transfer signature drift', result['reasons'])
        self.assertIn('no incremental transfer reuse', result['reasons'])
