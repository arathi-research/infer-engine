"""Boundary and accounting tests for the finite GDN panel."""
import unittest

import native_payback_inputs as inputs
import native_gdn_score as score


ARMS = ('A1', 'B1', 'B2', 'A2')
TASKS = (0, 1, 2, 4, 5, 6, 8, 9, 10)


def grades(flags=(True, True, True)):
    return [dict(domain=domain, name=name, checks=2, primary=ok, holdout=ok,
                 verified=ok, elapsed_ns=100)
            for (domain, name), ok in zip(inputs.CASES, flags, strict=True)]


def evidence():
    arms = {}
    for arm in ARMS:
        rows = [dict(elapsed_ns=1000, first_ns=500, capture_ns=0, restore_ns=0,
                     captured_bytes=0, restored_bytes=0, cache_bytes=0,
                     gdn_device_bytes=0, gdn_d2d_bytes=0, gdn_status_bytes=0)
                for _ in range(13)]
        for i in (0, 4, 8):
            rows[i]['capture_ns'] = 100
        for i in (1, 2, 5, 6, 9, 10):
            rows[i]['restore_ns'] = 100
        arms[arm] = dict(rows=rows, elapsed_ns=13000)
    return {'arms': arms}


def change_total(metrics, arm, field, target, indices=TASKS):
    rows = metrics['arms'][arm]['rows']
    rows[indices[0]][field] += target - sum(rows[i][field] for i in indices)


def candidate(metrics, arm, primary=810, reply=8535, first=4500):
    change_total(metrics, arm, 'capture_ns', primary - 600, (0, 4, 8))
    change_total(metrics, arm, 'elapsed_ns', reply)
    change_total(metrics, arm, 'first_ns', first)


class GdnScore(unittest.TestCase):
    def test_exact_stability_and_lead_ties(self):
        metrics = evidence()
        change_total(metrics, 'A2', 'capture_ns', 390, (0, 4, 8))
        change_total(metrics, 'A2', 'elapsed_ns', 9930)  # 10230 / 9300 = 1.10
        for arm in ('B1', 'B2'):
            candidate(metrics, arm)  # checkpoint 810/900; charged 8835/9300
        outcome, timing = score.evaluate({}, metrics, grades())
        self.assertEqual(outcome, 'lead')
        self.assertTrue(timing['stable'])
        self.assertTrue(timing['end_to_end_lead'])
        metrics['arms']['A2']['rows'][0]['capture_ns'] += 1
        self.assertEqual(score.evaluate({}, metrics, grades())[0], 'noisy')

    def test_slower_candidate_and_exact_regression_boundary(self):
        metrics = evidence()
        candidate(metrics, 'B1', reply=9279, first=4635)  # charged 9579 = 103% of 9300
        candidate(metrics, 'B2', reply=9279, first=4635)
        self.assertEqual(score.evaluate({}, metrics, grades())[0], 'placement_lead')
        metrics['arms']['B2']['rows'][0]['first_ns'] += 1
        self.assertEqual(score.evaluate({}, metrics, grades())[0], 'retain')
        candidate(metrics, 'B2', primary=811, reply=8535)
        self.assertEqual(score.evaluate({}, metrics, grades())[0], 'retain')

    def test_noisy_reply_and_failed_check_is_charged(self):
        metrics = evidence()
        for arm in ('B1', 'B2'):
            candidate(metrics, arm)
        coding = grades((True, True, False))
        outcome, timing = score.evaluate({}, metrics, coding)
        self.assertEqual(outcome, 'lead')
        self.assertEqual(timing['checks_elapsed_ns'], 300)
        self.assertEqual(timing['arms']['B1']['charged_reply_ns'], 8835)
        outcome, timing = score.evaluate({}, metrics, grades((True, False, False)))
        self.assertEqual(outcome, 'coding_failure')
        self.assertFalse(timing['placement_lead'] or timing['end_to_end_lead'])
        change_total(metrics, 'A2', 'elapsed_ns', 9931)
        self.assertEqual(score.evaluate({}, metrics, coding)[0], 'noisy')

    def test_six_hits_controls_and_all_transfer_totals(self):
        metrics = evidence()
        for arm in ARMS:
            rows = metrics['arms'][arm]['rows']
            rows[11].update(restore_ns=700, elapsed_ns=12345, gdn_status_bytes=4,
                            restored_bytes=17, gdn_d2d_bytes=19)
            rows[12].update(restore_ns=800, elapsed_ns=23456, gdn_status_bytes=8,
                            restored_bytes=23, gdn_d2d_bytes=29)
        _, timing = score.evaluate({}, metrics, grades())
        arm = timing['arms']['A1']
        self.assertEqual(arm['restore_ns'], 600)
        self.assertEqual(arm['reply_ns'], 9000)
        self.assertEqual(arm['first_ns'], 4500)
        self.assertEqual(arm['all_first_ns'], 6500)
        self.assertEqual(arm['all_capture_ns'], 300)
        self.assertEqual(arm['all_restore_ns'], 2100)
        self.assertEqual(arm['revision_elapsed_ns'], [12345, 23456])
        self.assertEqual(arm['reset_elapsed_ns'], [1000, 1000])
        self.assertEqual((arm['restored_bytes'], arm['gdn_d2d_bytes'], arm['gdn_status_bytes']), (40, 48, 12))


if __name__ == '__main__':
    unittest.main()
