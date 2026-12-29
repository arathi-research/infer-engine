import unittest

from deep256_panel import Invalid
from deep256_retry_insurance import _compare, regression
from test_deep256_lazy_score import _bundle, _retry


class RetryInsurance(unittest.TestCase):
    def test_retry_rescues_and_charges_full_payload(self):
        bundle = _bundle()
        for f in ('A1', 'A2'):
            row = bundle['full'][f]['repairs']['rows'][0]
            _retry(row, True)
            bundle['full'][f]['holdouts'][row['name']].append(dict(answer='b' * 64, ok=True))
        bundle['direct']['A1']['cases'][0].update(primary=False, verified=False)
        pairs, prior, losses = _compare(bundle)
        pair = pairs['repairs']['direct_A1_full_A1']
        self.assertEqual(pair['eager'], dict(solved=16, calls=17, input_tokens=1360))
        self.assertEqual(pair['previous']['solved'], 15)
        self.assertEqual(pair['previous']['input_tokens'], 420)
        self.assertEqual(pair['insured']['solved'], 16)
        self.assertEqual(pair['insured']['calls'], 18)
        self.assertEqual(pair['insured']['input_tokens'], 520)
        self.assertEqual(pair['insured']['rescues'], 1)
        self.assertEqual((len(prior), len(losses)), (1, 0))
        self.assertEqual(pair['token_budget'], 500)

    def test_hidden_only_failure_never_escalates(self):
        bundle = _bundle()
        bundle['direct']['A1']['cases'][0].update(holdout=False, verified=False)
        pairs, prior, losses = _compare(bundle)
        pair = pairs['repairs']['direct_A1_full_A1']
        self.assertEqual(pair['insured']['calls'], 16)
        self.assertEqual(pair['insured']['input_tokens'], 320)
        self.assertEqual(pair['insured']['losses'], 1)
        self.assertFalse(pair['screen'])
        self.assertEqual((len(prior), len(losses)), (1, 1))

    def test_rejects_reordered_and_unbound_regression(self):
        bundle = _bundle()
        with self.assertRaises(Invalid):
            regression(bundle)
        bundle['direct']['A1']['cases'][0], bundle['direct']['A1']['cases'][1] = (
            bundle['direct']['A1']['cases'][1], bundle['direct']['A1']['cases'][0])
        with self.assertRaises(Invalid):
            _compare(bundle)


if __name__ == '__main__':
    unittest.main()
