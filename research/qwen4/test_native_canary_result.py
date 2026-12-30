"""A clean transport is not a new coding win or permission to serve the model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import deep256_campaign_guard as guard
import native_canary_plan as ticket
import native_canary_result as evidence
import native_repair_inputs as repairs
import native_session_plan as session


class CanaryReview(unittest.TestCase):
    def setUp(self):
        self.proof = dict(restored=True, ledger='completed',
                          host=dict(clean=True, observer_warning=False, terminal_swap_in=0))
        self.captured = dict(records=[dict(arm='A1')])
        self.review = dict(difference=None, metrics=dict(api=dict(matched_requests=14),
                           projects=dict(checked=13, changed=[])))
        self.grades = []
        for case in repairs.CASES:
            if case is None:
                continue
            domain, name = case
            ok = name != 'rollup_failures'
            self.grades.append(dict(domain=domain, name=name, checks=2, verified=ok,
                                    primary=ok, holdout=ok, elapsed_ns=100))

    def decision(self, grades):
        return evidence._decision({}, self.captured, self.proof, self.review, grades)

    def test_reference_includes_the_failed_repair_and_both_verdicts(self):
        result = self.decision(self.grades)
        self.assertEqual(result['outcome'], 'reference_match')
        self.assertFalse(result['deployment'])
        self.assertFalse(result['timing'])
        public = evidence.public(result)
        self.assertEqual(sum(r['verified'] for r in public['coding']), 11)
        self.assertNotIn('elapsed_ns', public['coding'][0])
        self.grades[9]['primary'] = True
        self.assertEqual(self.decision(self.grades)['outcome'], 'grade_drift')
        self.grades.reverse()
        with self.assertRaisesRegex(ValueError, 'identity'):
            self.decision(self.grades)

    def test_valid_grade_does_not_override_a_transport_or_token_regression(self):
        self.proof['ledger'] = 'rejected'
        self.review['difference'] = dict(group='api', request=8, field='sse_content')
        self.assertEqual(self.decision(self.grades)['outcome'], 'mismatch')
        self.review['difference'] = dict(group='projects', request=0, field='answer_ids')
        self.review['metrics']['projects']['changed'] = [0]
        self.assertEqual(self.decision(self.grades)['outcome'], 'mismatch')
        with self.assertRaisesRegex(RuntimeError, 'missing'):
            self.decision(None)

    def test_wire_or_reset_failure_denies_grading(self):
        self.proof['ledger'] = 'rejected'
        self.review['difference'] = dict(group='wire', request=14, field='response_identity')
        with self.assertRaisesRegex(RuntimeError, 'unexpected'):
            self.decision(self.grades)
        self.review['difference'] = dict(group='projects', request=6, field='reset_answer')
        self.review['metrics']['projects'] = dict(checked=6)
        self.assertEqual(self.decision(None)['outcome'], 'mismatch')
        with self.assertRaisesRegex(RuntimeError, 'unexpected'):
            self.decision(self.grades)

    def test_no_grade_after_pressure_or_unverified_return(self):
        initial = self.proof['host']
        for change in (dict(clean=False), dict(observer_warning=True), dict(terminal_swap_in=1)):
            self.proof['host'] = dict(initial, **change)
            with self.subTest(change=change), self.assertRaisesRegex(RuntimeError, 'unexpected'):
                self.decision(self.grades)
            self.assertEqual(self.decision(None)['outcome'], 'return_review')
        self.proof.update(host=initial, restored=False)
        with self.assertRaisesRegex(RuntimeError, 'unexpected'):
            self.decision(self.grades)


class CanaryGrant(unittest.TestCase):
    def test_no_other_worker_file_input_or_long_grant(self):
        with TemporaryDirectory() as d:
            run = Path(d)
            cfg = {'args': ['--pack', '/pack', '--native', '/native', '--ple-gguf', '/ple']}
            rows = [dict(status=200) for _ in range(27)]
            plan = dict(schema=1, issue=225, track=ticket.TRACK, parent=ticket.PARENT, revision='rev',
                        run=d, at=100, boot='boot', seconds=600, recovery=180, minimum_s=340,
                        arm_s=300, binary_sha256=ticket.BINARY_SHA, program='a'*64, cfg=cfg,
                        argv=[*cfg['args'], '--guarded'], inputs={},
                        diagnostic=dict(requests={'A': rows}, specs={'A1': dict(requests=rows)}))
            for change in (dict(argv=session.smoke.worker_args(run, cfg)), dict(seconds=5760),
                           dict(arm_s=245), dict(recovery=120), dict(minimum_s=300),
                           dict(diagnostic=dict(requests={'A': rows}, specs={'A1': dict(requests=rows[:-1])}))):
                changed = dict(plan, **change)
                changed['bindings'] = session._arm_bindings(changed)
                with self.subTest(fields=list(change)), self.assertRaises(RuntimeError):
                    session._validate(changed, guard.digest(changed), 101, issue=225, track=ticket.TRACK,
                                      parent=ticket.PARENT, count=27)
            with self.assertRaisesRegex(RuntimeError, 'only one'):
                ticket.command(run, plan, 'A2')
            plan['inputs'][str(run/'infer-engine')] = dict(sha=ticket.BINARY_SHA)
            with self.assertRaisesRegex(RuntimeError, 'executable'):
                ticket.validate(plan, guard.digest(plan), 101)
            plan['inputs'] = {str(run/'infer-canary'): dict(sha=ticket.BINARY_SHA)}
            with self.assertRaisesRegex(RuntimeError, 'workload'):
                ticket.validate(plan, guard.digest(plan), 101)


if __name__ == '__main__':
    unittest.main()
