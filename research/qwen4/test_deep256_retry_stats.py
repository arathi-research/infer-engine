import unittest

from deep256_retry_stats import compare


def arm(solved, seconds=1):
    return [dict(name=str(i), seconds=seconds, checks=[dict(ok=False), dict(ok=i < solved)])
            for i in range(16)]


class RetryStats(unittest.TestCase):
    def test_counts_new_solves_and_failed_task_time_against_faster_flank(self):
        trial = arm(12, 2)
        trial[-1]['seconds'] = 6
        result = compare(arm(6, 2.2), trial, arm(6, 2))
        self.assertTrue(result['passed'], result['reasons'])
        self.assertAlmostEqual(result['ratio'], (12 / 36) / (6 / 32))
        self.assertAlmostEqual(result['drift'], 1.1)
        self.assertEqual(result['gained'], list(map(str, range(6, 12))))
        self.assertEqual(result['lost'], [])

    def test_one_extra_solve_without_speedup_is_inconclusive(self):
        baseline = arm(8)
        result = compare(baseline, arm(9), baseline)
        self.assertFalse(result['passed'])
        self.assertEqual(result['ratio'], 9 / 8)
        self.assertEqual(result['paired_ci95'][0], 1)
        self.assertTrue(compare(baseline, arm(9, .8), baseline)['passed'])

    def test_speed_cannot_replace_new_solves_or_hide_regressions(self):
        self.assertFalse(compare(arm(8), arm(8, .5), arm(8))['passed'])
        trial = arm(12, .5)
        trial[2]['checks'][-1]['ok'] = False
        result = compare(arm(8), trial, arm(8))
        self.assertGreater(result['paired_ci95'][0], 1)
        self.assertEqual(result['lost'], ['2'])
        self.assertFalse(result['passed'])

    def test_zero_trial_draws_remain_in_interval(self):
        result = compare(arm(8), arm(1, .01), arm(8))
        self.assertEqual(result['paired_ci95'][0], 0)
        self.assertGreater(result['paired_ci95'][1], 0)

    def test_one_percent_is_not_enough_even_with_positive_interval(self):
        baseline = arm(8, 100)
        for row in baseline[8:]:
            row['seconds'] = 1
        result = compare(baseline, arm(16, 100), baseline)
        self.assertEqual(result['ratio'], 1.01)
        self.assertGreater(result['paired_ci95'][0], 1)
        self.assertFalse(result['passed'])

    def test_gain_must_beat_drift(self):
        result = compare(arm(8), arm(12, .75), arm(8, 2))
        self.assertGreater(result['paired_ci95'][0], 1)
        self.assertEqual(result['ratio'], result['drift'])
        self.assertFalse(result['passed'])

    def test_requires_shared_baseline_and_first_pass(self):
        for n in (0, 5):
            self.assertFalse(compare(arm(n), arm(16), arm(n))['passed'])
        self.assertFalse(compare(arm(8), arm(16), arm(9))['passed'])
        trial = arm(16)
        trial[0]['checks'] = [dict(ok=True)]
        self.assertFalse(compare(arm(8), trial, arm(8))['passed'])

    def test_rejects_unpaired_or_malformed_rows(self):
        trial = arm(16)
        self.assertFalse(compare(arm(8), trial[:-1], arm(8))['passed'])
        self.assertFalse(compare(arm(8), trial[::-1], arm(8))['passed'])
        for value in (0, -1, True, float('inf'), float('nan')):
            trial[1]['seconds'] = value
            self.assertFalse(compare(arm(8), trial, arm(8))['passed'])
        rows = arm(8), arm(16), arm(8)
        for batch in rows:
            batch[1]['name'] = batch[0]['name']
        self.assertFalse(compare(*rows)['passed'])
