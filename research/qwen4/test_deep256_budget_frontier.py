"""Portable token-budget and identity-loss checks on independent fixed responses."""
import unittest

import deep256_budget_frontier as frontier
from deep256_panel import Invalid


def _row(n, answer, *, primary=True, holdout=True):
    return dict(n=n, out=1, answer=answer, primary=primary, holdout=holdout,
                verified=primary and holdout is not False)


def _panel(short_costs, retries):
    tasks = {}
    for i, short in enumerate(short_costs):
        name = 'abcde'[i]
        task = dict(full=_row(2000, f'{name}-full'),
                    short=_row(short, f'{name}-short', primary=name not in retries))
        if name in retries:
            task.update(fresh_full=_row(2000, f'{name}-fresh', primary=False),
                        fresh_retry=_row(2200, f'{name}-retry'))
        tasks[name] = task
    return tasks


def _replay(tasks):
    costs = frontier._pristine(dict(S1=tasks, S2=dict(reversed(tasks.items()))))
    return frontier._replay(tasks, tuple(tasks), costs, sum(n for n, _ in costs.values()))


class BudgetFrontier(unittest.TestCase):
    def test_future_shorts_are_reserved_and_equality_is_admitted(self):
        # The threshold is 6,000; all short calls plus the required full call
        # and the retry ceiling cost either 6,000 or 6,001.
        cases = ((124, 2200, set(), 4664, 6), (124, 3536, set(), 6000, 6), (125, 2200, {'a'}, 2465, 5))
        for last_short, retry, denied, charge, calls in cases:
            with self.subTest(last_short=last_short, retry=retry):
                tasks = _panel((100, 120, 120, last_short), 'a')
                tasks['a']['fresh_retry']['n'] = retry
                (work, final), changed = _replay(tasks)
                self.assertEqual(changed, denied)
                self.assertEqual((work['prompt'], work['calls']), (charge, calls))
                self.assertTrue(frontier._saves_quarter(work['prompt'], 8000))
                self.assertEqual(work['routes_influenced'], len(denied))
                self.assertEqual(final['a']['answer'], 'a-fresh' if denied else 'a-retry')

    def test_exhaustion_denies_optional_retries_but_not_full_fallbacks(self):
        tasks = _panel((100,) * 5, 'abc')
        (work, final), denied = _replay(tasks)
        self.assertEqual(denied, {'b', 'c'})
        self.assertEqual((work['revisions_admitted'], work['calls'], work['prompt']), (1, 9, 8700))
        self.assertEqual([final[name]['answer'] for name in 'abc'], ['a-retry', 'b-fresh', 'c-fresh'])
        self.assertFalse(frontier._saves_quarter(work['prompt'], 10000))

    def test_grades_and_unspent_retry_cost_do_not_control_admission(self):
        tasks = _panel((100,) * 5, 'a')
        (before, _), _ = _replay(tasks)
        tasks['a']['short'] = _row(100, 'other-short', primary=False, holdout=False)
        tasks['a']['fresh_full'] = _row(2000, 'other-full', primary=False, holdout=False)
        tasks['a']['fresh_retry'] = _row(4000, 'other-retry', holdout=False)
        tasks['b']['short'] = _row(100, 'hidden-only-miss', holdout=False)
        (after, final), denied = _replay(tasks)
        self.assertEqual(denied, set())
        self.assertEqual((after['revisions_admitted'], after['calls']), (1, before['calls']))
        self.assertEqual((after['prompt'], after['ceiling_breaches'], after['ceiling_excess_prompt']), (6500, 1, 464))
        self.assertTrue(frontier._saves_quarter(after['prompt'], 10000))
        self.assertEqual(final['b']['answer'], 'hidden-only-miss')
        self.assertEqual(before['verified'] - after['verified'], 2)

    def test_every_rotation_detects_equal_count_losses_against_both_stocks(self):
        tasks = _panel((100,) * 5, 'ab')
        reversed_tasks = dict(reversed(tasks.items()))
        costs = frontier._pristine(dict(S1=tasks, S2=reversed_tasks))
        fresh = {name: ((task['short'], task['fresh_full']) if name in 'ab' else (task['short'],))
                 for name, task in tasks.items()}
        insured = {name: (*path, tasks[name]['fresh_retry']) if name in 'ab' else path
                   for name, path in fresh.items()}
        policies = dict(fresh=frontier._view(fresh), insured=frontier._view(insured))
        stocks = {label: frontier._view({name: (_row(2000, f'{name}-retry' if name == winner else f'{name}-full',
                                                     holdout=name != loser),) for name in tasks})
                  for label, winner, loser in (('S1', 'a', 'b'), ('S2', 'b', 'a'))}

        for arm, expected_winners in ((tasks, 'abaaa'), (reversed_tasks, 'bbbba')):
            orders, influenced = frontier._rotations(arm, costs, 10000, stocks, policies)
            self.assertEqual(influenced, {'a', 'b'})
            self.assertEqual([item['shift'] for item in orders], list(range(5)))
            for item, winner in zip(orders, expected_winners):
                with self.subTest(first_retry=winner, shift=item['shift']):
                    self.assertTrue(item['saves_quarter'])
                    self.assertFalse(item['passed'])
                    self.assertEqual(item['budget']['verified'], 4)
                    self.assertEqual(item['budget']['routes_influenced'], 1)
                    self.assertEqual(item['against_fresh']['gained'], 1)
                    self.assertEqual(item['against_insured']['lost'], 1)
                    for label, stock_winner in (('S1', 'a'), ('S2', 'b')):
                        comparison = item['against_eager'][label]
                        mismatch = winner != stock_winner
                        self.assertEqual((comparison['lost'], comparison['gained']), (int(mismatch),) * 2)
                        self.assertEqual(comparison['answers_changed'], 4 + mismatch)

    def test_observed_ceiling_breach_is_visible_even_when_retry_is_denied(self):
        tasks = _panel((100, 120, 120, 125), 'a')
        tasks['a']['fresh_retry'] = _row(4000, 'over-bound')
        (work, _), denied = _replay(tasks)
        self.assertEqual((work['prompt'], work['ceiling_breaches'], denied), (2465, 0, {'a'}))
        costs = frontier._pristine(dict(S1=tasks, S2=tasks))
        self.assertEqual(frontier._observed_ceiling(tasks, costs),
                         dict(breaches=1, breached_prompt=4000, excess_prompt=464))

    def test_pristine_costs_must_match_by_identity_across_starts(self):
        first = _panel((100, 200), '')
        for role in ('short', 'full'):
            with self.subTest(role=role):
                other = dict(reversed(_panel((100, 200), '').items()))
                other['a'][role]['n'] -= 1
                other['b'][role]['n'] += 1
                with self.assertRaises(Invalid):
                    frontier._pristine(dict(S1=first, S2=other))

    def test_regression_is_charged_as_insured_and_must_pass_on_both_starts(self):
        full = _row(2000, 'eager-miss', primary=False)
        short = _row(100, 'short-miss', primary=False)
        fresh = _row(2000, 'fresh-miss', primary=False)
        fix = _row(5000, 'repair')
        eager = frontier._view({'r': (full, _row(2200, 'eager-retry', primary=False))})
        fresh_only = frontier._view({'r': (short, fresh)})
        insured = frontier._view({'r': (short, fresh, fix)})
        verified = dict(eager=eager, fresh=fresh_only, insured=insured)
        result = frontier._regression(dict(S1=verified, S2=verified))
        self.assertTrue(result['preserved'])
        self.assertEqual(result['starts']['S2']['policies']['insured']['work']['prompt'], 7100)
        failed = dict(verified, insured=frontier._view({'r': (short, fresh, _row(5000, 'bad', holdout=False))}))
        self.assertFalse(frontier._regression(dict(S1=verified, S2=failed))['preserved'])


if __name__ == '__main__':
    unittest.main()
