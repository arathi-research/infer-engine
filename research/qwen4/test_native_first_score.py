"""Boundaries and component accounting for the fixed-inventory panel."""
import unittest

import native_payback_inputs as inputs
import native_first_score as score


TASKS = (0, 1, 2, 4, 5, 6, 8, 9, 10)


def grades(flags=(True, True, True)):
    return [dict(domain=domain, name=name, checks=2, primary=ok, holdout=ok,
                 verified=ok, elapsed_ns=100)
            for (domain, name), ok in zip(inputs.CASES, flags, strict=True)]


def evidence():
    arms = {}
    for arm in ('A1', 'B1', 'B2', 'A2'):
        candidate = arm.startswith('B')
        rows = []
        for _ in range(13):
            profile = dict(slots=8192 if candidate else 4096, windows=1, calls=40,
                           cpu_jobs=10, cpu_rows=20 if candidate else 30, gpu_rows=300,
                           run_ns=200, dispatch_ns=50 if candidate else 60,
                           doorbell_ns=20, commit_ns=20, wait_ns=10, wait_calls=2,
                           reset_ns=0, widths=[1, 0, 0, 0, 0, 0, 0, 0])
            rows.append(dict(first_ns=900 if candidate else 1000,
                             elapsed_ns=1800 if candidate else 2000,
                             capture_ns=10, restore_ns=10, first=profile))
        arms[arm] = dict(rows=rows, elapsed_ns=30000)
    return dict(arms=arms)


def set_total(data, arm, field, target):
    rows = data['arms'][arm]['rows']
    rows[0][field] += target - sum(rows[i][field] for i in TASKS)


class FirstScore(unittest.TestCase):
    def test_lead_accounting_and_controls(self):
        outcome, timing = score.evaluate({}, evidence(), grades())
        self.assertEqual(outcome, 'lead')
        arm = timing['arms']['A1']
        self.assertEqual((arm['first_ns'], arm['reply_ns'], arm['charged_reply_ns']), (9000, 18000, 18300))
        self.assertEqual((arm['post_first_ns'], arm['checkpoint_ns']), (9000, 180))
        self.assertEqual((arm['run_ns'], arm['dispatch_ns'], arm['doorbell_ns'], arm['remaining_run_ns']),
                         (1800, 540, 180, 1080))
        self.assertEqual(arm['other_ns'], 9000 - 1800 - 180 - 90 - 180)
        self.assertEqual(len(arm['cuts']), 3)
        self.assertEqual(set(arm['controls']), {'3', '7', '11', '12'})
        self.assertEqual(arm['cuts'][0]['cpu_rows'], 90)

    def test_exact_five_percent_and_slower_candidate(self):
        data = evidence()
        for arm in ('B1', 'B2'):
            set_total(data, arm, 'first_ns', 8550)
            set_total(data, arm, 'elapsed_ns', 17085)  # 17385 charged: exactly 95% of 18300
        self.assertEqual(score.evaluate({}, data, grades())[0], 'lead')
        set_total(data, 'B2', 'first_ns', 8551)
        outcome, timing = score.evaluate({}, data, grades())
        self.assertEqual(outcome, 'retain')
        self.assertFalse(timing['gates']['first_saving'])

    def test_stability_and_spread_boundaries(self):
        data = evidence()
        set_total(data, 'A2', 'first_ns', 9900)
        for arm in ('B1', 'B2'):
            set_total(data, arm, 'first_ns', 8100)
        self.assertEqual(score.evaluate({}, data, grades())[0], 'retain')  # saving equals spread
        for arm in ('B1', 'B2'):
            set_total(data, arm, 'first_ns', 8099)
        self.assertEqual(score.evaluate({}, data, grades())[0], 'lead')
        set_total(data, 'A2', 'first_ns', 9901)
        self.assertEqual(score.evaluate({}, data, grades())[0], 'noisy')

    def test_failed_checks_are_charged_and_override_noise(self):
        data = evidence()
        set_total(data, 'A2', 'elapsed_ns', 22000)
        outcome, timing = score.evaluate({}, data, grades((True, False, True)))
        self.assertEqual(outcome, 'coding_failure')
        self.assertEqual(timing['arms']['A1']['charged_reply_ns'], 18300)

    def test_work_gates_are_strict_and_per_arm(self):
        data = evidence()
        for row in data['arms']['B2']['rows']:
            row['first']['cpu_rows'] = 30
        outcome, timing = score.evaluate({}, data, grades())
        self.assertEqual(outcome, 'retain')
        self.assertFalse(timing['gates']['fewer_cpu_rows'])
        for row in data['arms']['B2']['rows']:
            row['first']['cpu_rows'] = 20
            row['first']['dispatch_ns'] = 60
        self.assertFalse(score.evaluate({}, data, grades())[1]['gates']['less_dispatch'])

    def test_reject_incomplete_slots_and_bad_intervals(self):
        data = evidence()
        data['arms']['B2']['rows'].pop()
        with self.assertRaises(ValueError):
            score.evaluate({}, data, grades())
        data = evidence()
        data['arms']['B2']['rows'][2]['first']['slots'] = 4096
        with self.assertRaises(ValueError):
            score.evaluate({}, data, grades())
        data = evidence()
        data['arms']['A1']['rows'][0]['first']['dispatch_ns'] = 300
        with self.assertRaises(ValueError):
            score.evaluate({}, data, grades())


if __name__ == '__main__':
    unittest.main()
