"""Post-handback and sealed replay boundaries without a worker or grader."""
import unittest
from unittest.mock import Mock, patch

import native_gdn_result as result
import native_inputs


class GdnResult(unittest.TestCase):
    def setUp(self):
        self.plan = {'diagnostic': {}}
        self.captured = {'records': [{'arm': arm} for arm in native_inputs.ORDER], 'difference': None}
        self.proof = dict(restored=True, ledger='completed',
                          host=dict(clean=True, observer_warning=False, terminal_swap_in=0))
        self.observed = {'difference': None, 'metrics': {'arms': {}}}
        self.check = self.enterContext(patch.object(result, '_check', return_value=({}, self.observed)))
        self.grader = self.enterContext(patch.object(result.oracle, 'check'))
        self.decision = self.enterContext(patch.object(result.repairs, '_decision', return_value={'coding': None}))

    def test_rejected_handback_never_grades(self):
        self.proof['host']['clean'] = False
        result.finalize(None, self.plan, self.captured, self.proof, {})
        self.grader.assert_not_called()
        self.assertIsNone(self.decision.call_args.args[4])

    def test_mismatched_prefix_never_grades(self):
        self.captured.update(records=self.captured['records'][:2], difference={'row': 1})
        self.observed['difference'] = {'row': 1}
        result.finalize(None, self.plan, self.captured, self.proof, {})
        self.grader.assert_not_called()
        self.assertIsNone(self.decision.call_args.args[4])

    def test_replay_checks_binding_without_regrading(self):
        coding = [{'verified': True}]
        saved = {'coding': coding}
        binding = result.repairs._grade_binding(self.plan, self.captured, self.proof, self.observed)
        files = Mock()
        files.sealed.side_effect = lambda name: (binding if name == 'grading-start.json'
                                                else dict(binding, coding=coding))
        self.decision.return_value = saved
        with patch.object(result.session, '_replay_envelope', return_value=(
                files, saved, self.plan, self.captured, self.proof)), \
             patch.object(result.ticket, 'reference', return_value={}):
            self.assertEqual(result.replay(None, 'digest'), saved)
            self.grader.assert_not_called()
            self.observed['metrics']['changed'] = True
            with self.assertRaises(RuntimeError):
                result.replay(None, 'digest')
            self.grader.assert_not_called()

    def test_public_grade_is_aggregate_only(self):
        decision = {'coding': [dict(primary=True, holdout=False, verified=False, elapsed_ns=7,
                                    domain='private', name='private')]}
        self.assertEqual(result.public(decision)['coding'],
                         dict(tasks=1, primary=1, holdout=0, verified=0))


if __name__ == '__main__':
    unittest.main()
