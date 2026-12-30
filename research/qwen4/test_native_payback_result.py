"""Exercise the complete payback comparison on sealed portable row fixtures."""
from hashlib import sha256
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import native_inputs
import native_payback_result as result
import run_native_smoke as smoke
import test_native_payback_oracle as fixture


class PaybackResult(unittest.TestCase):
    def setUp(self):
        data = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.enterContext(patch.dict(os.environ, {'INFER_DATA_DIR': str(data)}))
        self.run = data/'qwen4-trial/optimization/public-215-AAAAAAAA'
        self.run.mkdir(parents=True, mode=0o700)
        self.panel = fixture.PaybackOracle()
        self.addCleanup(self.panel.doCleanups)
        self.panel.setUp()
        self.plan = dict(diagnostic=self.panel.diagnostic)
        self.proof = dict(restored=True, ledger='completed',
                          host=dict(clean=True, observer_warning=False, terminal_swap_in=0))
        self.enterContext(patch.object(result.ticket, 'reference', return_value=self.panel.reference))
        self.enterContext(patch.object(result.parity, 'handback', return_value=self.proof))
        self.enterContext(patch.object(result, 'arm_proof', self._arm))
        smoke._durable(self.run/'plan.json', self.plan)
        smoke._durable(self.run/'attempt.json', {'at': 10})

    @staticmethod
    def _arm(run, plan, arm, earlier, seals):
        folder = run/'comparison'/arm
        return smoke._sealed(folder/'capture.json'), result.capture.read(folder, seals)

    def capture(self, arms=native_inputs.ORDER, difference=None):
        records = []
        for arm in arms:
            folder = self.run/'comparison'/arm
            folder.mkdir(parents=True, mode=0o700)
            path = folder/'output.jsonl'
            path.write_bytes(fixture.bundle(self.panel.rows[arm])['output'])
            path.chmod(0o600)
            record = dict(arm=arm, seals=result.capture.seal(folder), proof=dict(load_and_generate_s=1.0))
            smoke._durable(folder/'capture.json', record)
            records.append(record)
        captured = dict(records=records, difference=difference)
        smoke._durable(self.run/'comparison/panel.json', captured)
        smoke._durable(self.run/'handback.json', self.proof)
        return captured

    def finish(self, captured):
        return result.finalize(self.run, self.plan, captured, self.proof, self.panel.reference)

    def test_exact_replay_counts_three_solutions_and_never_grades_again(self):
        captured = self.capture()
        with patch.object(result.oracle, 'monotonic_ns', side_effect=range(6)):
            saved = self.finish(captured)
        path = self.run/'diagnostic.json'
        smoke._durable(path, saved)
        seal = sha256(path.read_bytes()).hexdigest()
        self.assertEqual(result.public(saved)['coding'], dict(tasks=3, primary=3, holdout=3, verified=3))
        self.assertEqual(saved['timing']['cuts'][-1]['cells'][-1]['cost_ns']['A1'], 208 + 209 + 210 + 3)
        self.assertEqual(result.replay(self.run, seal), saved)
        with self.assertRaises(FileExistsError):
            self.finish(captured)
        self.assertEqual(self.panel.grader.call_count, 3)
        receipt = self.run/'grading.json'
        altered = smoke._sealed(receipt)
        # The clock fixture charges exactly 1 ns. Boolean True compares
        # equal to 1 in Python, but must never authenticate as a time.
        altered['coding'][2]['elapsed_ns'] = True
        receipt.unlink()
        smoke._durable(receipt, altered)
        with self.assertRaisesRegex(RuntimeError, 'grading seal'):
            result.replay(self.run, seal)
        self.assertEqual(self.panel.grader.call_count, 3)

    def test_first_control_divergence_stops_even_before_first_candidate(self):
        self.panel.rows['A1'][11].update(ids=[11], text='alternate')
        difference = dict(left='A1', right='A1', control_request=2, request=11, field='ids', position=0)
        verdict = self.finish(self.capture(('A1',), difference))
        self.assertEqual((verdict['outcome'], verdict['timing'], verdict['coding']), ('mismatch', False, None))
        self.assertFalse((self.run/'grading-start.json').exists())
        self.panel.grader.assert_not_called()

    def test_pressure_or_mutated_capture_never_produces_a_cost_verdict(self):
        self.proof['host']['clean'] = False
        captured = self.capture()
        verdict = self.finish(captured)
        self.assertEqual((verdict['outcome'], verdict['timing'], verdict['coding']), ('return_review', False, None))
        path = self.run/'comparison/B1/output.jsonl'
        path.chmod(0o600)
        path.write_bytes(fixture.bundle(self.panel.rows['A1'])['output'])
        path.chmod(0o400)
        with self.assertRaisesRegex(ValueError, 'seal mismatch'):
            self.finish(captured)
        self.panel.grader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
