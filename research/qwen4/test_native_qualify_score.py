"""Qualification accounting and decision boundaries without live execution."""
import unittest

import native_repair_inputs as inputs
import native_qualify_score as score


ARMS = ('A1', 'B1', 'B2', 'A2')
TASKS = tuple(i for i, case in enumerate(inputs.CASES) if case is not None)


def grades():
    return [dict(domain=domain, name=name, checks=2, primary=ok, holdout=ok,
                 verified=ok, elapsed_ns=100)
            for domain, name in (case for case in inputs.CASES if case is not None)
            for ok in [(domain, name) != ('telemetry', 'rollup_failures')]]


def evidence():
    arms = {}
    for arm in ARMS:
        candidate = arm.startswith('B')
        rows = []
        for i in range(13):
            profile = dict(slots=8192 if candidate else 4096, windows=1, calls=40,
                           cpu_jobs=10, cpu_rows=20 if candidate else 30, gpu_rows=300,
                           run_ns=200, dispatch_ns=50 if candidate else 60,
                           doorbell_ns=20, commit_ns=20, wait_ns=10, wait_calls=2, reset_ns=0)
            rows.append(dict(first_ns=900 if candidate else 1000,
                             elapsed_ns=8000 if candidate else 10000,
                             capture_ns=10, restore_ns=10, first=profile,
                             reused=int(i not in (0, 6, 7)), captured_bytes=0,
                             restored_bytes=0, cache_bytes=0))
        arms[arm] = dict(rows=rows, elapsed_ns=sum(r['elapsed_ns'] for r in rows))
    return dict(arms=arms)


def row(data, arm, ordinal):
    return data['arms'][arm]['rows'][ordinal]


class QualifyScore(unittest.TestCase):
    def test_complete_cost_includes_reset_and_all_grades(self):
        outcome, result = score.evaluate({}, evidence(), grades())
        self.assertEqual(outcome, 'lead')
        arm = result['arms']['A1']
        self.assertEqual(arm['cost_ns'], 131200)
        self.assertEqual(arm['reset_elapsed_ns'], 10000)
        self.assertEqual(arm['task']['first_ns'], 12000)
        self.assertEqual(sum(p['cost_ns'] for p in arm['projects'].values()), 121200)
        failed = next(i for i, case in enumerate(inputs.CASES) if case == ('telemetry', 'rollup_failures'))
        self.assertEqual(arm['ordinals'][str(failed)]['cost_ns'], 10100)
        self.assertEqual(result['verified'], 11)

    def test_quality_displacement_is_failure_even_if_count_unchanged(self):
        coding = grades()
        failed = next(i for i, grade in enumerate(coding) if not grade['verified'])
        for key in ('primary', 'holdout', 'verified'):
            coding[failed][key] = True
            coding[0][key] = False
        self.assertEqual(score.evaluate({}, evidence(), coding)[0], 'coding_failure')

    def test_unverified_case_must_still_match_both_original_verdicts(self):
        coding = grades()
        next(g for g in coding if not g['verified'])['primary'] = True
        self.assertEqual(score.evaluate({}, evidence(), coding)[0], 'coding_failure')

    def test_individual_boundaries_are_not_masked(self):
        data = evidence()
        row(data, 'B1', 0)['first_ns'] = 1030
        row(data, 'B1', 0)['elapsed_ns'] = 10303  # (10000 + 100) * 1.03
        outcome, result = score.evaluate({}, data, grades())
        self.assertEqual(outcome, 'lead')
        self.assertTrue(result['ordinal_checks']['0']['first'])
        self.assertTrue(result['ordinal_checks']['0']['cost'])
        row(data, 'B1', 0)['elapsed_ns'] += 1
        self.assertFalse(score.evaluate({}, data, grades())[1]['gates']['individual'])
        row(data, 'B1', 0)['elapsed_ns'] -= 1
        row(data, 'B1', 0)['first_ns'] += 1
        self.assertFalse(score.evaluate({}, data, grades())[1]['gates']['individual'])

    def test_project_regression_not_masked_by_other_project(self):
        data = evidence()
        for i in range(7, 13):
            row(data, 'B2', i)['elapsed_ns'] = 9600
        outcome, result = score.evaluate({}, data, grades())
        self.assertEqual(outcome, 'retain')
        self.assertFalse(result['project_checks']['telemetry'])
        self.assertTrue(result['project_checks']['library'])
        self.assertTrue(result['gates']['cost_saving'])

    def test_exact_primary_thresholds_and_integer_floors(self):
        data = evidence()
        for arm in ('B1', 'B2'):
            for i in range(13):
                row(data, arm, i)['elapsed_ns'] = 8990
            row(data, arm, 6)['elapsed_ns'] += 10
            for i in TASKS:
                row(data, arm, i)['first_ns'] = 950
        outcome, result = score.evaluate({}, data, grades())
        self.assertEqual(outcome, 'lead')
        self.assertTrue(result['gates']['cost_saving'])
        self.assertTrue(result['gates']['first_saving'])
        row(data, 'B2', 6)['elapsed_ns'] += 1
        self.assertFalse(score.evaluate({}, data, grades())[1]['gates']['cost_saving'])
        row(data, 'B2', 6)['elapsed_ns'] -= 1
        row(data, 'B2', 0)['first_ns'] += 1
        self.assertFalse(score.evaluate({}, data, grades())[1]['gates']['first_saving'])

    def test_saving_must_strictly_exceed_control_spread(self):
        data = evidence()
        for i in TASKS:
            row(data, 'A2', i)['first_ns'] = 1050
            for arm in ('B1', 'B2'):
                row(data, arm, i)['first_ns'] = 950
        _, result = score.evaluate({}, data, grades())
        self.assertTrue(result['gates']['first_saving'])
        self.assertFalse(result['gates']['first_beyond_spread'])

    def test_stability_spread_and_strict_work_floors(self):
        data = evidence()
        for i in TASKS:
            row(data, 'A2', i)['first_ns'] = 1100
        self.assertTrue(score.evaluate({}, data, grades())[1]['gates']['stable_first'])
        row(data, 'A2', 0)['first_ns'] += 1
        self.assertEqual(score.evaluate({}, data, grades())[0], 'noisy')
        data = evidence()
        for i in TASKS:
            row(data, 'B1', i)['first']['cpu_rows'] = 30
        self.assertFalse(score.evaluate({}, data, grades())[1]['gates']['fewer_cpu_rows'])
        data = evidence()
        for i in TASKS:
            row(data, 'B2', i)['first']['dispatch_ns'] = 60
        self.assertFalse(score.evaluate({}, data, grades())[1]['gates']['less_dispatch'])

    def test_missing_and_invalid_accounting_rejected(self):
        data = evidence()
        row(data, 'B2', 4)['first']['slots'] = 4096
        with self.assertRaisesRegex(ValueError, 'slots'):
            score.evaluate({}, data, grades())
        data = evidence()
        data['arms']['B1']['rows'].pop()
        with self.assertRaises(ValueError):
            score.evaluate({}, data, grades())
        data = evidence()
        row(data, 'A1', 6)['elapsed_ns'] = 0
        with self.assertRaises(ValueError):
            score.evaluate({}, data, grades())


if __name__ == '__main__':
    unittest.main()
