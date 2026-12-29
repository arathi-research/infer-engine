"""Portable checks on mirrored pristine project receipts."""
import json
import unittest

from deep256_dependency_value import _analyze
from deep256_panel import Invalid, digest
from deep256_repairs import MISMATCH

_DEPENDENCIES = {
    ('library', 'no_deps'): (),
    ('library', 'one_dep'): ('policy.py',),
    ('library', 'many_deps'): ('policy.py', 'base.py'),
    ('telemetry', 'metrics_dep'): ('metric.py',),
}


def _required(domain, name):
    return _DEPENDENCIES[domain, name]


def _row(name, role, n, out, *, primary=True, holdout=True, same_answer_as=None):
    return dict(role=role, request=digest([name, role]), n=n, out=out,
                answer=digest([name, same_answer_as or role]), prior=None, reason='' if primary else MISMATCH,
                primary=primary, holdout=holdout, verified=primary and holdout)


def _groups():
    groups = {}
    for start in ('S1', 'S2'):
        projects = {'library': {}, 'telemetry': {}}
        for domain, name in _DEPENDENCIES:
            if name == 'no_deps':
                full = _row(name, 'full', 100, 12, same_answer_as='selected')
                selected = local = _row(name, 'selected', 10, 8)
            elif name == 'one_dep':
                full, selected = _row(name, 'full', 100, 12), _row(name, 'selected', 25, 8)
                local = _row(name, 'local', 10, 4, holdout=False)
            elif name == 'many_deps':
                full, selected = _row(name, 'full', 100, 12), _row(name, 'selected', 40, 12)
                local = _row(name, 'local', 10, 7, primary=False, holdout=False)
            else:
                full = _row(name, 'full', 100, 12)
                selected = _row(name, 'selected', 25, 15, same_answer_as='local')
                local = _row(name, 'local', 10, 15)
            projects[domain][name] = dict(full=full, selected=selected, local=local)
        if start == 'S2':
            projects = {d: dict(reversed(list(tasks.items()))) for d, tasks in projects.items()}
        groups[start] = projects
    return groups


class DependencyValue(unittest.TestCase):
    def test_strata_shared_requests_and_distinct_task_sign(self):
        data = _groups()
        report = _analyze(data, _required)
        self.assertTrue(report['screen'])
        self.assertEqual({s: view['tasks'] for s, view in report['strata'].items()},
                         {'local': 1, 'direct': 2, 'transitive': 1})
        aggregate = report['aggregate']
        for start in aggregate['starts'].values():
            self.assertEqual(start['observations'], 11)
            self.assertEqual(start['routes']['local']['observations'], 3)
            local = start['contrasts']['selected_vs_local']
            self.assertEqual((local['distinct_pairs'], local['shared_observations']), (3, 1))
            # Equal answer fingerprints from different requests are still distinct observations.
            self.assertEqual((local['same_answer'], local['changed_answer'], local['independent_gains']), (1, 2, 2))
            full = start['contrasts']['selected_vs_full']
            self.assertEqual((full['shorter_inputs'], full['shorter_input_and_output']), (4, 2))
            self.assertEqual(full['shorter_output_fraction'], .5)
        both = aggregate['paired_both_starts']['selected_vs_local']
        self.assertEqual(both['sign'], dict(gained=2, lost=0, discordant=2, exact_two_sided_p=.5))
        self.assertEqual((both['robust_rescues'], both['robust_cleared_silent_misses']), (2, 1))
        local_stratum = report['strata']['local']['paired_both_starts']['selected_vs_local']
        self.assertEqual(local_stratum['distinct_tasks'], 0)
        self.assertIsNone(local_stratum['sign']['exact_two_sided_p'])
        encoded = json.dumps(report, allow_nan=False)
        self.assertNotIn('no_deps', encoded)
        self.assertNotIn(data['S1']['library']['one_dep']['selected']['answer'], encoded)

    def test_robust_and_mixed_changes_use_pristine_only(self):
        data = _groups()
        # A gain in both-start reliability need not be a robust two-start rescue.
        data['S2']['library']['one_dep']['local'].update(holdout=True, verified=True,
                                                        answer=digest('other local answer'))
        for start in data.values():
            start['library']['many_deps']['selected'].update(holdout=False, verified=False)
            task = start['telemetry']['metrics_dep']
            task['full'].update(primary=False, holdout=False, verified=False, reason=MISMATCH)
            task['full_retry'] = _row('metrics_dep', 'full_retry', 120, 10)
            task['full_retry'].update(prior=task['full']['answer'])
        report = _analyze(data, _required)
        self.assertFalse(report['screen'])
        aggregate = report['aggregate']
        self.assertEqual(aggregate['robust_silent_misses']['selected'], 1)
        local = aggregate['paired_both_starts']['selected_vs_local']
        self.assertEqual((local['sign']['gained'], local['robust_rescues']), (1, 0))
        self.assertEqual((local['answer_changes_in_both_starts'], local['stable_answer_changes']), (2, 1))
        full = aggregate['paired_both_starts']['selected_vs_full']
        self.assertEqual((full['robust_regressions'], full['robust_rescues'], full['robust_added_silent_misses']),
                         (1, 1, 1))
        self.assertEqual(aggregate['starts']['S2']['routes']['full']['verified'], 3)

    def test_requires_an_observed_public_verdict_not_missing_feedback(self):
        for reason in (None, '', 'unexpected feedback'):
            data = _groups()
            row = data['S1']['library']['one_dep']['selected']
            row.update(primary=False, verified=False, reason=reason)
            with self.subTest(reason=reason), self.assertRaises(Invalid):
                _analyze(data, _required)

    def test_rejects_misaligned_or_nonpristine_rows(self):
        data = _groups()
        del data['S2']['library']['many_deps']
        with self.assertRaises(Invalid):
            _analyze(data, _required)
        data = _groups()
        task = data['S1']['library']['no_deps']
        task['local'] = dict(task['selected'], answer=digest('second local observation'))
        with self.assertRaises(Invalid):
            _analyze(data, _required)
        data = _groups()
        data['S1']['library']['one_dep']['selected']['prior'] = digest('pristine prior')
        with self.assertRaises(Invalid):
            _analyze(data, _required)


if __name__ == '__main__':
    unittest.main()
