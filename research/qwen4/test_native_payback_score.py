"""Finite-panel cost and decision tests; no worker or grader is run."""

import unittest

import native_payback_inputs as inputs
import native_payback_score as score


_ARMS = ('A1', 'B1', 'B2', 'A2')


def grade(verified=True):
    return [dict(domain=domain, name=name, checks=2, primary=ok, holdout=ok,
                 verified=ok, elapsed_ns=10)
            for (domain, name), ok in zip(inputs.CASES, verified if isinstance(verified, tuple)
                                           else (verified,) * 3, strict=True)]


def evidence():
    diagnostic = {'requests': {'A': [{'cut': cut} for cut in
                                    (8, 8, 8, 0, 384, 384, 384, 0, 800, 800, 800, 800, 800)]}}
    arms = {}
    for arm in _ARMS:
        rows = [dict(elapsed_ns=90, first_ns=2, captured_bytes=0,
                     restored_bytes=0, cache_bytes=0) for _ in range(13)]
        arms[arm] = {'rows': rows, 'elapsed_ns': 13 * 90}
    return diagnostic, {'arms': arms}, grade()


def set_group(metrics, arm, values, start=8):
    for i, value in enumerate(values, start):
        metrics['arms'][arm]['rows'][i]['elapsed_ns'] = value
    metrics['arms'][arm]['elapsed_ns'] = sum(row['elapsed_ns'] for row in metrics['arms'][arm]['rows'])


class PaybackScore(unittest.TestCase):
    def test_exact_useful_and_stability_boundaries(self):
        diagnostic, metrics, coding = evidence()
        set_group(metrics, 'A2', [100] * 3)  # 110 versus faster 100
        for arm in ('B1', 'B2'):
            set_group(metrics, arm, [80] * 3)  # exactly 90% including checks
        outcome, timing = score.evaluate(diagnostic, metrics, coding)
        cell = timing['cuts'][-1]['cells'][-1]
        self.assertEqual(outcome, 'lead')
        self.assertTrue(cell['stable'] and cell['strict'] and cell['useful'])
        self.assertEqual(timing['cuts'][-1]['useful_threshold'], 1)
        set_group(metrics, 'B2', [81, 80, 80])
        outcome, timing = score.evaluate(diagnostic, metrics, coding)
        self.assertEqual(outcome, 'retain')
        self.assertTrue(timing['cuts'][-1]['cells'][-1]['strict'])
        self.assertFalse(timing['cuts'][-1]['cells'][-1]['useful'])
        set_group(metrics, 'A2', [101, 100, 100])
        outcome, timing = score.evaluate(diagnostic, metrics, coding)
        self.assertEqual(outcome, 'noisy')
        self.assertFalse(timing['cuts'][-1]['cells'][-1]['stable'])

    def test_ties_and_slower_flank_are_not_payback(self):
        diagnostic, metrics, coding = evidence()
        set_group(metrics, 'A2', [95] * 3)
        set_group(metrics, 'B1', [90] * 3)
        set_group(metrics, 'B2', [92] * 3)
        outcome, timing = score.evaluate(diagnostic, metrics, coding)
        cell = timing['cuts'][-1]['cells'][-1]
        self.assertEqual(outcome, 'retain')
        self.assertFalse(cell['strict'])
        self.assertFalse(cell['useful'])
        self.assertIsNone(timing['cuts'][-1]['strict_threshold'])

    def test_nonmonotone_threshold_uses_only_observed_cells(self):
        diagnostic, metrics, coding = evidence()
        for arm in ('B1', 'B2'):
            set_group(metrics, arm, [80, 110, 50])
        outcome, timing = score.evaluate(diagnostic, metrics, coding)
        group = timing['cuts'][-1]
        self.assertEqual(outcome, 'lead')
        self.assertEqual([cell['useful'] for cell in group['cells']], [True, False, True])
        self.assertEqual(group['useful_threshold'], 3)
        self.assertEqual(group['strict_threshold'], 3)

    def test_quality_and_failed_task_cost(self):
        diagnostic, metrics, _ = evidence()
        coding = grade((False, True, True))
        for arm in ('B1', 'B2'):
            set_group(metrics, arm, [80, 80, 80])
        outcome, timing = score.evaluate(diagnostic, metrics, coding)
        group = timing['cuts'][-1]
        self.assertEqual(outcome, 'lead')
        self.assertFalse(group['cells'][0]['quality'])
        self.assertEqual(group['useful_threshold'], 2)
        self.assertEqual(group['cells'][1]['cost_ns']['B1'], 180)
        outcome, timing = score.evaluate(diagnostic, metrics, grade((False, False, True)))
        self.assertEqual(outcome, 'coding_failure')
        self.assertIsNone(timing['cuts'][-1]['useful_threshold'])

    def test_controls_and_revision_reported_but_excluded(self):
        diagnostic, metrics, coding = evidence()
        for arm in _ARMS:
            rows = metrics['arms'][arm]['rows']
            for i, value in zip((3, 7, 11, 12), (1000, 2000, 3000, 4000), strict=True):
                rows[i]['elapsed_ns'] = value
            rows[11]['captured_bytes'] = 7
            rows[12]['restored_bytes'] = 9
            rows[12]['cache_bytes'] = 11
            metrics['arms'][arm]['elapsed_ns'] = sum(row['elapsed_ns'] for row in rows)
        _, timing = score.evaluate(diagnostic, metrics, coding)
        arm = timing['arms']['B1']
        self.assertEqual(arm['reset_elapsed_ns'], [1000, 2000])
        self.assertEqual(arm['revision_elapsed_ns'], [3000, 4000])
        self.assertEqual(arm['elapsed_ns'], 10810)
        self.assertEqual((arm['captured_bytes'], arm['restored_bytes'], arm['peak_cache_bytes']), (7, 9, 11))
        self.assertEqual(arm['first_ns'], 26)
        self.assertEqual(timing['cuts'][-1]['cells'][-1]['cost_ns']['B1'], 300)


if __name__ == '__main__':
    unittest.main()
