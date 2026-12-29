"""Numerical tests for first-call public and independent-probe triggers."""
import unittest

import deep256_trigger_regret as regret


def row(primary, holdout, probe, n=10, out=2):
    return dict(primary=primary, holdout=holdout, verified=primary and holdout,
                probe=probe, n=n, out=out)


def task(short, full=None):
    return {'short': short, 'full': full if full is not None else short}


def groups(dispatch, settlement):
    return {'S1': {'dispatch': dispatch[0], 'settlement': settlement[0]},
            'S2': {'dispatch': dispatch[1], 'settlement': settlement[1]}}


class TriggerRegret(unittest.TestCase):
    def test_classification_and_first_call_billing(self):
        rows = [row(False, False, False, 11), row(True, False, False, 12),
                row(True, False, True, 13), row(True, True, False, 14),
                row(True, True, True, 15)]
        result = regret._metrics(regret._counts(rows))
        self.assertEqual((result['public_fail'], result['silent_fail']), (1, 2))
        self.assertEqual((result['extra_escalations'], result['correct_reroutes']), (2, 1))
        self.assertEqual((result['prompt_tokens'], result['output_tokens']), (65, 10))
        self.assertEqual(result['public_only']['unseen_silent_failures'], 2)
        combined = result['primary_plus_probe']
        self.assertEqual((combined['true_detections'], combined['untouched']), (2, 2))
        self.assertEqual(combined['unseen_silent_failures'], 1)
        self.assertEqual(combined['precision'], 2 / 3)
        self.assertEqual(combined['silent_coverage'], .5)

    def test_aggregate_exposure_and_per_start_missing(self):
        detected = task(row(True, False, False))
        correct = task(row(True, True, True))
        g = groups(({'a': detected}, {'a': correct}),
                   ({'b': correct}, {'b': detected}))
        result = regret._evaluate(g)
        self.assertTrue(result['screen'])
        self.assertTrue(result['starts']['S2']['dispatch']['short']['missing_silent_exposure'])
        self.assertTrue(result['starts']['S1']['settlement']['short']['missing_silent_exposure'])
        self.assertFalse(result['aggregate']['dispatch']['short']['missing_silent_exposure'])
        self.assertIsNone(result['starts']['S2']['dispatch']['short']['primary_plus_probe']['silent_coverage'])

    def test_missing_domain_and_correct_reroute_fail(self):
        detected = task(row(True, False, False))
        correct = task(row(True, True, True))
        needless = task(row(True, True, False))
        result = regret._evaluate(groups(({'a': detected}, {'b': needless}),
                                         ({'a': correct}, {'b': correct})))
        self.assertFalse(result['screen'])
        self.assertFalse(result['domain_gates']['dispatch'])
        self.assertFalse(result['domain_gates']['settlement'])
        self.assertTrue(result['aggregate']['settlement']['short']['missing_silent_exposure'])

    def test_half_threshold_and_writer_separation(self):
        failure = row(True, False, True)
        detected = row(True, False, False)
        correct = row(True, True, True)
        arm = {'x': task(detected, correct), 'y': task(failure, correct)}
        result = regret._evaluate(groups((arm, {}), (arm, {})))
        self.assertTrue(result['screen'])
        self.assertEqual(result['aggregate']['dispatch']['short']['primary_plus_probe']['silent_coverage'], .5)
        self.assertIsNone(result['aggregate']['dispatch']['full']['primary_plus_probe']['silent_coverage'])


if __name__ == '__main__':
    unittest.main()
