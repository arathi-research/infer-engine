"""Portable checks for pre-request selection and charged paired comparisons."""
from dataclasses import replace
import unittest

import deep256_first_choice as study
import deep256_hard_controls as controls
from deep256_panel import Invalid


def row(n, primary=True, holdout=True, answer='same'):
    return dict(n=n, out=3, primary=primary, holdout=holdout,
                verified=primary and holdout, answer=answer)


def task(short_n=100):
    return dict(full=row(1000), short=row(short_n))


def with_broken(record, source):
    return replace(record, primary=replace(record.primary, broken=source))


class FirstChoice(unittest.TestCase):
    def test_decision_threshold_and_invalid_syntax(self):
        suites = controls.suites().copy()
        records = list(suites['dispatch'])
        seven = 'def f(x):\n' + '    if x: x -= 1\n' * 7 + '    return x\n'
        eight = 'def f(x):\n' + '    if x: x -= 1\n' * 8 + '    return x\n'
        records[0] = with_broken(records[0], seven)
        records[1] = with_broken(records[1], eight)
        suites['dispatch'] = tuple(records)
        choices = study._choices(suites)['dispatch']
        self.assertFalse(choices[records[0].primary.task.name])
        self.assertTrue(choices[records[1].primary.task.name])
        records[0] = with_broken(records[0], 'def broken(')
        suites['dispatch'] = tuple(records)
        with self.assertRaises(Invalid):
            study._choices(suites)

    def test_extra_calls_and_independent_failure_are_charged(self):
        tasks = {'a': dict(short=row(10, False, False), fresh_full=row(100, False, False),
                           fresh_retry=row(110, True, False, 'other'))}
        summary, final = study._view(tasks, {'a': False})
        self.assertEqual((summary['calls'], summary['max_calls'], summary['prompt'],
                          summary['extra_prompt'], summary['output']), (3, 3, 220, 210, 9))
        self.assertEqual(summary['independent_failures'], 1)
        self.assertFalse(final['a']['verified'])

    def test_cutoff_paired_loss_and_sentinel_exclusion(self):
        suites = controls.suites()
        groups = {}
        for start in ('S1', 'S2'):
            groups[start] = {domain: {r.primary.task.name: task(511 if i == 0 else 512)
                                      for i, r in enumerate(records)}
                             for domain, records in suites.items()}
            groups[start]['regression'] = {'sentinel': task()}
        name = suites['dispatch'][0].primary.task.name
        groups['S1']['dispatch'][name]['short'] = row(511, True, False, 'different')
        result = study._evaluate(groups, suites)
        views = result['domains']['dispatch']['starts']['S1']
        self.assertEqual(views['length']['full_first'], 5)
        self.assertEqual(views['length']['cases'], 6)
        comparison = result['domains']['dispatch']['comparisons']['S1']['length']['eager']['S1']
        self.assertEqual((comparison['lost'], comparison['changed_repairs']), (1, 1))
        self.assertFalse(comparison['preserves'])

    def test_savings_boundary(self):
        old = ({'prompt': 400}, {'a': row(1)})
        new = ({'prompt': 300}, {'a': row(1)})
        self.assertTrue(study._contrast(old, new)['saves_quarter'])
        new[0]['prompt'] = 301
        self.assertFalse(study._contrast(old, new)['saves_quarter'])


if __name__ == '__main__':
    unittest.main()
