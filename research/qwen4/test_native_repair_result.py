"""Portable post-return accounting and replay edge cases for project repairs."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import native_inputs
import native_repair_inputs as inputs
import native_repair_result as result


ORDER = native_inputs.ORDER


def grades():
    return [dict(domain=domain, name=name, checks=2, primary=True, holdout=True,
                 verified=True, elapsed_ns=1) for case in inputs.CASES if case is not None
            for domain, name in (case,)]


def observed(costs):
    arms = {}
    for arm in ORDER:
        rows = []
        for i in range(13):
            elapsed = costs[arm] - 24 if i == 6 else 1
            hit = arm[0] == 'B' and i in (*range(1, 6), *range(8, 13))
            saved = arm[0] == 'B' and i in (0, 7)
            rows.append(dict(first_ns=1, elapsed_ns=elapsed, reused=8 if hit else 0,
                             captured_bytes=100 if saved else 0, restored_bytes=200 if hit else 0,
                             cache_bytes=120 if arm[0] == 'B' and i != 6 else 0))
        arms[arm] = dict(rows=rows, elapsed_ns=sum(row['elapsed_ns'] for row in rows))
    return dict(difference=None, metrics=dict(arms=arms), coding=None)


class RepairResultTest(unittest.TestCase):
    def setUp(self):
        self.plan = {'diagnostic': {}}
        self.captured = dict(records=[{'arm': arm} for arm in ORDER], difference=None)
        self.proof = dict(restored=True, ledger='completed',
                          host=dict(clean=True, observer_warning=False, terminal_swap_in=0))
        self.coding = grades()

    def decision(self, costs, coding=None):
        return result._decision(self.plan, self.captured, self.proof, observed(costs),
                                self.coding if coding is None else coding)

    def test_exact_costs_and_both_prespecified_boundaries(self):
        costs = dict(A1=1000, A2=1100, B1=900, B2=900)
        decision = self.decision(costs)
        self.assertEqual(decision['outcome'], 'lead')
        timing = decision['timing']
        self.assertEqual(timing['checks_elapsed_ns'], 12)
        for arm in ORDER:
            total = timing['arms'][arm]
            self.assertEqual(total['cost_ns'], costs[arm])
            self.assertEqual(total['reset_elapsed_ns'], costs[arm] - 24)
            self.assertEqual(sum(p['cost_ns'] for p in total['projects'].values()) + total['reset_elapsed_ns'], costs[arm])
            self.assertEqual(total['hits'], 10 if arm[0] == 'B' else 0)
            for project in total['projects'].values():
                self.assertEqual((project['cold']['requests'], project['warm']['requests']), (1, 5))
                self.assertEqual(project['checks_elapsed_ns'], 6)
        self.assertEqual(self.decision(dict(costs, A2=1101))['outcome'], 'noisy')
        self.assertEqual(self.decision(dict(costs, B2=901))['outcome'], 'retain')
        # A saving against only the slower control is insufficient.
        self.assertEqual(self.decision(dict(A1=1000, A2=1100, B1=950, B2=900))['outcome'], 'retain')

    def test_partial_failures_charged_but_zero_domain_blocks(self):
        coding = grades()
        coding[0].update(primary=False, verified=False, elapsed_ns=5)
        decision = self.decision(dict(A1=1000, A2=1000, B1=899, B2=899), coding)
        self.assertEqual(decision['outcome'], 'lead')
        self.assertEqual(decision['timing']['checks_elapsed_ns'], 16)
        self.assertEqual(decision['timing']['arms']['A1']['cost_ns'], 1004)
        domain = coding[0]['domain']
        for row in coding:
            if row['domain'] == domain:
                row.update(holdout=False, verified=False)
        decision = self.decision(dict(A1=1000, A2=1000, B1=900, B2=900), coding)
        self.assertEqual(decision['outcome'], 'coding_failure')
        self.assertEqual(decision['timing']['checks_elapsed_ns'], 16)
        self.assertNotIn('elapsed_ns', result.public(decision)['coding'][0])

    def test_unequal_partial_and_dirty_host_are_never_graded(self):
        for captured, proof, outcome in (
            (dict(records=self.captured['records'][:2], difference={'field': 'ids'}), self.proof, 'mismatch'),
            (dict(records=self.captured['records'], difference={'field': 'finish_reason'}), self.proof, 'mismatch'),
            (self.captured, dict(self.proof, restored=False), 'return_review'),
            (self.captured, dict(self.proof, host=dict(self.proof['host'], clean=False)), 'return_review'),
            (self.captured, dict(self.proof, host=dict(self.proof['host'], observer_warning=True)), 'return_review'),
            (self.captured, dict(self.proof, host=dict(self.proof['host'], terminal_swap_in=1)), 'return_review'),
            (self.captured, dict(self.proof, host=dict(self.proof['host'], terminal_swap_in=False)), 'return_review'),
        ):
            with self.subTest(outcome=outcome, proof=proof):
                ob = observed(dict.fromkeys(ORDER, 1000))
                ob['difference'] = captured['difference']
                with patch.object(result, '_check', return_value=({}, ob)), patch.object(result.oracle, 'check') as check:
                    decision = result.finalize(Path('/unused'), self.plan, captured, proof, object())
                check.assert_not_called()
                self.assertEqual((decision['outcome'], decision['coding'], decision['timing']), (outcome, None, False))

    def test_replay_never_regrades_and_rejects_stale_seal(self):
        ob = observed(dict(A1=1000, A2=1000, B1=900, B2=900))
        saved = result._decision(self.plan, self.captured, self.proof, ob, self.coding)
        binding = result._grade_binding(self.plan, self.captured, self.proof, ob)
        files = {'plan.json': self.plan, 'comparison/panel.json': self.captured, 'attempt.json': {},
                 'handback.json': self.proof, 'grading-start.json': binding,
                 'grading.json': dict(binding, coding=self.coding)}

        class Evidence:
            def __init__(self, run):
                self.files = {}
            def read(self, name):
                self.files[name] = 'seal'
                return json.dumps(saved)
            def sealed(self, name):
                return files[name]

        with patch.dict('os.environ', {'INFER_DATA_DIR': '/unused'}), \
             patch.object(result.guard, 'private'), patch.object(result.parity.handoff, '_Evidence', Evidence), \
             patch.object(result.parity, 'handback', return_value=self.proof), \
             patch.object(result.ticket, 'reference', return_value=object()), \
             patch.object(result, '_check', return_value=({}, ob)), patch.object(result.oracle, 'check') as check:
            self.assertEqual(result.replay(Path('/unused'), 'seal'), saved)
            files['grading.json'] = dict(binding, coding=grades()[:-1])
            with self.assertRaisesRegex(RuntimeError, 'stale or changed grading seal'):
                result.replay(Path('/unused'), 'seal')
            altered = grades()
            altered[0]['primary'] = 1
            files['grading.json'] = dict(binding, coding=altered)
            with self.assertRaisesRegex(RuntimeError, 'stale or changed grading seal'):
                result.replay(Path('/unused'), 'seal')
            check.assert_not_called()

    def test_grading_attempt_is_consumed_even_on_failure(self):
        ob = observed(dict.fromkeys(ORDER, 1000))
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            with patch.object(result, '_check', return_value=({}, ob)), \
                 patch.object(result.smoke, '_sealed', side_effect=lambda path: self.proof if path.name == 'handback.json' else {}), \
                 patch.object(result.parity, 'handback', return_value=self.proof), \
                 patch.object(result.oracle, 'check', side_effect=ValueError('partial grading')) as check:
                with self.assertRaisesRegex(ValueError, 'partial grading'):
                    result.finalize(run, self.plan, self.captured, self.proof, object())
                with self.assertRaises(FileExistsError):
                    result.finalize(run, self.plan, self.captured, self.proof, object())
                self.assertEqual(check.call_count, 1)


if __name__ == '__main__':
    unittest.main()
