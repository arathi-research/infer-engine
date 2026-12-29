"""Numerical checks for hard-panel policy replay and paired decisions."""
import unittest

import deep256_hard_score as score


def row(primary, holdout, tokens, answer, seconds=1):
    return dict(primary=primary, holdout=holdout, verified=primary and holdout is not False,
                n=tokens, out=1, verdict_s=seconds, answer=answer)


class HardScore(unittest.TestCase):
    def test_only_observed_policy_path_is_charged(self):
        tasks = {'a': dict(full=row(False, True, 100, 'a'), eager_retry=row(True, True, 110, 'b'),
                           short=row(False, True, 10, 'c'), fresh_full=row(False, True, 100, 'd'),
                           fresh_retry=row(True, True, 110, 'e')),
                 'b': dict(full=row(True, True, 100, 'f'), short=row(True, False, 10, 'g'))}
        eager, _ = score._policy(tasks, 'eager', True)
        fresh, fresh_final = score._policy(tasks, 'fresh', True)
        insured, insured_final = score._policy(tasks, 'insured', True)
        self.assertEqual((eager['calls'], eager['prompt'], eager['verified']), (3, 310, 2))
        self.assertEqual((fresh['calls'], fresh['prompt'], fresh['verified']), (3, 120, 0))
        self.assertEqual((insured['calls'], insured['prompt'], insured['verified']), (4, 230, 1))
        self.assertFalse(fresh_final['a']['verified'])
        self.assertTrue(insured_final['a']['verified'])
        self.assertEqual(insured['first_hidden_only'], 1)

    def test_hidden_only_failure_on_fresh_full_cannot_trigger_insurance(self):
        failed = row(False, False, 10, 'first')
        hidden = row(True, False, 100, 'second')
        task = dict(short=failed, fresh_full=hidden)
        self.assertEqual(score.calls(task, 'insured'), (failed, hidden))
        result, final = score._policy({'a': task}, 'insured', False)
        self.assertEqual((result['calls'], result['prompt'], result['hidden_only']), (2, 110, 1))
        self.assertFalse(final['a']['verified'])

    def test_identity_loss_and_exact_thresholds(self):
        control = ({'prompt': 400, 'verified': 2, 'verdict_s': 10},
                   {'a': row(True, True, 1, 'a'), 'b': row(True, True, 1, 'b')})
        trial = ({'prompt': 300, 'verified': 2, 'verdict_s': 8},
                 {'a': row(True, True, 1, 'a'), 'b': row(True, True, 1, 'b')})
        self.assertTrue(score._contrast(control, trial, True)['passed'])
        trial[1]['a'] = row(True, False, 1, 'c')
        trial[1]['c'] = row(True, True, 1, 'd')
        self.assertFalse(score._contrast(control, trial, True)['gates']['no_verified_loss'])
        self.assertFalse(score._contrast(control, trial, False)['passed'])
        self.assertNotIn('rate_gain', score._contrast(control, trial, False))

    def test_missing_independent_check_is_not_a_failure(self):
        task = {'a': dict(full=row(True, None, 100, 'a'), short=row(True, None, 20, 'b'))}
        result, final = score._policy(task, 'fresh', False)
        self.assertEqual(result['verified'], 1)
        self.assertTrue(final['a']['verified'])
        self.assertNotIn('verdict_s', result)
        self.assertNotIn('verified_per_hour', result)

    def test_zero_eager_solutions_cannot_claim_rate_gain(self):
        values = {'a': row(False, False, 1, 'a')}
        control = ({'prompt': 10, 'verified': 0, 'verdict_s': 1}, values)
        trial = ({'prompt': 5, 'verified': 1, 'verdict_s': 1}, values)
        comparison = score._contrast(control, trial, True)
        self.assertIsNone(comparison['rate_gain'])
        self.assertFalse(comparison['gates']['rate_gain'])


if __name__ == '__main__':
    unittest.main()
