"""Handback, mismatch and replay gates without executing a worker or grader."""
import json
import unittest
from unittest.mock import Mock, patch

import native_first_result as result
import native_inputs


class FirstResult(unittest.TestCase):
    def setUp(self):
        self.plan = {'diagnostic': {}}
        self.captured = {'records': [{'arm': arm} for arm in native_inputs.ORDER], 'difference': None}
        self.proof = dict(restored=True, ledger='completed',
                          host=dict(clean=True, observer_warning=False, terminal_swap_in=0))
        self.observed = {'difference': None, 'metrics': {'arms': {}}}
        self.check = self.enterContext(patch.object(result, '_check', return_value=({}, self.observed)))
        self.grader = self.enterContext(patch.object(result.oracle, 'check'))
        self.decision = self.enterContext(patch.object(result.repairs, '_decision', return_value={'coding': None}))

    def test_rejects_missing_fences_wrong_slab_and_headroom_shortfall(self):
        mib = 1 << 20
        phases = ['plan', 'after_experts', 'after_verifier'] + ['request_fence'] * 13
        pending = [13914, 600, 512] + [0] * 13
        rows = [dict(phase=phase, slots=8192, stride=1_703_936, cache_bytes=13312 * mib,
                     device_target=2048 * mib, device_floor=1536 * mib, graph_bytes=512 * mib,
                     verifier_bytes=88 * mib, prefill_bytes=0, planned_device_free=4096 * mib,
                     device_free=(4096 + reserve) * mib, device_required=(2048 + reserve) * mib,
                     host_required=8192 * mib, host_free=8192 * mib, hard_floor_met=True, acceptable=True)
                for phase, reserve in zip(phases, pending, strict=True)]

        def log(entries):
            return b''.join(b'placement ' + json.dumps(r).encode() + b'\n' for r in entries)

        result._placement(log(rows), 'B1')
        with self.assertRaisesRegex(ValueError, 'fixed placement'):
            result._placement(log(rows), 'A1')
        with self.assertRaisesRegex(ValueError, 'fences'):
            result._placement(log(rows[:-1]), 'B1')
        # A true flag and sufficient free bytes do not prove the verifier and
        # pending graphs were actually included in the outstanding budget.
        with self.assertRaisesRegex(ValueError, 'fixed placement'):
            result._placement(log([rows[0], dict(rows[1], device_required=2048 * mib), *rows[2:]]), 'B1')
        for change in (dict(cache_bytes=6656 * mib), dict(acceptable=False), dict(hard_floor_met=1),
                       dict(planned_device_free=4096 * mib + 1), dict(device_free=float('inf')),
                       dict(device_free=2048 * mib - 1), dict(host_free=8192 * mib - 1)):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'fixed placement'):
                result._placement(log([*rows[:-1], dict(rows[-1], **change)]), 'B1')

    def test_unsafe_handback_never_grades(self):
        for field, value in (('clean', False), ('observer_warning', True), ('terminal_swap_in', 1)):
            with self.subTest(field=field):
                original = self.proof['host'][field]
                self.proof['host'][field] = value
                result.finalize(None, self.plan, self.captured, self.proof, {})
                self.grader.assert_not_called()
                self.assertIsNone(self.decision.call_args.args[4])
                self.proof['host'][field] = original

    def test_incomplete_or_mismatched_panel_never_grades(self):
        self.captured.update(records=self.captured['records'][:2], difference={'row': 1})
        self.observed['difference'] = {'row': 1}
        result.finalize(None, self.plan, self.captured, self.proof, {})
        self.grader.assert_not_called()
        self.assertIsNone(self.decision.call_args.args[4])

    def test_replay_binds_evidence_and_does_not_grade(self):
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
            self.observed['metrics']['changed'] = True
            with self.assertRaises(RuntimeError):
                result.replay(None, 'digest')
            self.grader.assert_not_called()

    def test_public_only_has_aggregate_grades(self):
        decision = {'coding': [dict(primary=True, holdout=False, verified=False, elapsed_ns=7,
                                    domain='private', name='private')]}
        self.assertEqual(result.public(decision)['coding'],
                         dict(tasks=1, primary=1, holdout=0, verified=0))
        self.assertIsNone(result.public({'coding': None})['coding'])


if __name__ == '__main__':
    unittest.main()
