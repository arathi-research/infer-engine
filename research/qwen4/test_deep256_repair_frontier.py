"""Portable edge cases for observed repair paths and integer price comparisons."""
import unittest

import deep256_repair_frontier as frontier
from deep256_panel import Invalid


def row(primary, holdout, tokens, output):
    return dict(primary=primary, holdout=holdout, verified=primary and holdout is not False,
                n=tokens, out=output)


class FrontierTests(unittest.TestCase):
    def test_pristine_fallback_does_not_take_full_feedback(self):
        task = dict(full=row(False, False, 100, 8), full_retry=row(True, True, 110, 9),
                    selected=row(False, False, 20, 2), selected_retry=row(True, True, 25, 3),
                    local=row(True, False, 5, 1))
        selected, final = frontier._policy({'a': task}, 'selected_full')
        self.assertEqual((selected['calls'], selected['input'], selected['output']), (2, 120, 10))
        self.assertFalse(final['a']['verified'])
        feedback, final = frontier._policy({'a': task}, 'selected_feedback')
        self.assertEqual((feedback['calls'], feedback['input']), (2, 45))
        self.assertTrue(final['a']['verified'])
        local, final = frontier._policy({'a': task}, 'local_full')
        self.assertEqual(local['calls'], 1)
        self.assertFalse(final['a']['verified'])
        self.assertEqual(local['hidden_only'], 1)

    def test_exact_threshold_and_all_price_gate(self):
        base = (dict(input=400, output=10), {'a': row(True, True, 1, 1)})
        trial = (dict(input=300, output=11), {'a': row(True, True, 1, 1)})
        comparison = frontier._compare(base, trial)
        self.assertTrue(comparison['gates']['input_saving'])
        self.assertFalse(comparison['gates']['no_larger_bill_any_price'])
        self.assertEqual(comparison['bill_difference'], dict(constant=-100, output_multiplier=1,
                         crossover=dict(numerator=100, denominator=1, nonnegative=True),
                         equal_at_all_prices=False))
        self.assertEqual(comparison['prices']['64'], -36)
        trial[0]['output'] = 10
        self.assertTrue(frontier._compare(base, trial)['passed'])

    def test_rational_crossover_and_task_pairing(self):
        base = (dict(input=10, output=4), {'a': row(True, True, 1, 1)})
        trial = (dict(input=9, output=7), {'a': row(False, False, 1, 1)})
        comparison = frontier._compare(base, trial)
        self.assertEqual(comparison['bill_difference']['crossover'],
                         dict(numerator=1, denominator=3, nonnegative=True))
        self.assertFalse(comparison['gates']['no_lost_solve'])
        with self.assertRaises(Invalid):
            frontier._compare(base, (trial[0], {'b': trial[1]['a']}))

    def test_worst_bill_uses_one_task_not_independent_maxima(self):
        tasks = {'a': {'local': row(True, True, 10, 0)},
                 'b': {'local': row(True, True, 1, 5)}}
        result, _ = frontier._policy(tasks, 'local_full')
        self.assertEqual(result['bills']['1'], {'total': 16, 'worst_task': 10})
        self.assertEqual(result['bills']['4']['worst_task'], 21)
        self.assertEqual(result['extra_calls'], 0)

    def test_bad_evidence_counts_rejected(self):
        with self.assertRaises(Invalid):
            frontier._policy({'a': {'local': row(True, True, -1, 0)}}, 'local_full')
        with self.assertRaises(Invalid):
            frontier._policy({}, 'local_full')


if __name__ == '__main__':
    unittest.main()
