"""Exercise dependency validation without running any submitted functions."""
from pathlib import Path
import unittest

import deep256_panel as p
import deep256_project_controls as controls


def _problem(name, contract):
    return (name, contract, f'def {name}(x): return x + 1', f'def {name}(x): return x - 1',
            tuple(([i], i + 1) for i in range(4)), tuple(([i], i + 1) for i in range(4, 7)),
            f'def {name}(x): return x % 4 + 1')


def _project():
    inventory = {'clock.py': 'BASE_HOURS = 12', 'quota.py': 'BASE_COUNT = 25',
                 'window.py': 'WINDOW_HOURS = BASE_HOURS * 2', 'carry.py': 'CARRY_LIMIT = BASE_COUNT + 10',
                 'display.py': 'UI_LABEL = "standard"', 'size.py': 'UNIT_SIZE = 4',
                 'backup.py': 'BACKUP_HOURS = WINDOW_HOURS + 1', 'region.py': 'REGION_ID = 2'}
    problems = tuple(_problem(name, contract) for name, contract in (
        ('a', 'Increment the value.'), ('b', 'Increment the value locally.'),
        ('c', 'Consult BASE_HOURS.'), ('d', 'Consult UNIT_SIZE.'),
        ('e', 'Consult BACKUP_HOURS.'), ('f', 'Consult CARRY_LIMIT.')))
    oracle = {'a': (), 'b': (), 'c': ('clock.py',), 'd': ('size.py',),
              'e': ('clock.py', 'window.py', 'backup.py'), 'f': ('quota.py', 'carry.py')}
    return inventory, problems, oracle


class ProjectControls(unittest.TestCase):
    def test_oracle_must_equal_entire_ordered_transitive_closure(self):
        files, problems, oracle = _project()
        controls._oracle(files, problems, oracle)
        for entry in (('window.py', 'backup.py'), ('clock.py', 'backup.py'),
                      ('clock.py', 'window.py', 'backup.py', 'region.py'),
                      ('window.py', 'clock.py', 'backup.py'), list(oracle['e'])):
            with self.subTest(entry=entry), self.assertRaises(p.Invalid):
                controls._oracle(files, problems, dict(oracle, e=entry))

    def test_consistent_oracle_does_not_make_transitive_task_direct(self):
        files, problems, oracle = _project()
        renamed = (*problems[:2], _problem('c', 'Consult WINDOW_HOURS.'), *problems[3:])
        with self.assertRaisesRegex(p.Invalid, 'dependency stratum'):
            controls._oracle(files, renamed, dict(oracle, c=('clock.py', 'window.py')))

    def test_transitive_task_cannot_name_an_intermediate_dependency(self):
        files, problems, oracle = _project()
        renamed = (*problems[:4], _problem('e', 'Consult BACKUP_HOURS and WINDOW_HOURS.'), problems[5])
        with self.assertRaisesRegex(p.Invalid, 'dependency stratum'):
            controls._oracle(files, renamed, oracle)

    def test_two_transitive_tasks_cannot_reuse_one_chain(self):
        files, problems, oracle = _project()
        repeated = (*problems[:-1], _problem('f', 'Also consult BACKUP_HOURS.'))
        with self.assertRaisesRegex(p.Invalid, 'reused transitive'):
            controls._oracle(files, repeated, dict(oracle, f=oracle['e']))

    def test_policy_typo_cannot_turn_into_a_local_control(self):
        files, problems, oracle = _project()
        typo = (_problem('a', 'Consult BASE_HORS.'), *problems[1:])
        with self.assertRaisesRegex(p.Invalid, 'undefined public policy symbol'):
            controls._oracle(files, typo, oracle)

    def test_policy_names_must_not_appear_in_broken_code(self):
        files, problems, oracle = _project()
        direct = problems[2]
        code_seeded = (*problems[:2], (*direct[:3], 'def c(x): return x + BASE_HOURS', *direct[4:]),
                       *problems[3:])
        with self.assertRaisesRegex(p.Invalid, 'policy symbol leaked'):
            controls._oracle(files, code_seeded, oracle)

    def test_namespace_rejects_collision_and_forward_dependency(self):
        files, problems, oracle = _project()
        with self.assertRaisesRegex(p.Invalid, 'ambiguous project policy binding'):
            controls._oracle({**files, 'region.py': 'BASE_HOURS = 15'}, problems, oracle)
        with self.assertRaisesRegex(p.Invalid, 'earlier file'):
            controls._oracle({'backup.py': files['backup.py'], **files}, problems, oracle)

    def test_task_names_must_be_distinct_across_projects(self):
        _, problems, _ = _project()
        seen = set()
        controls._records(problems, seen)
        with self.assertRaisesRegex(p.Invalid, 'reused project task name'):
            controls._records(problems, seen)

    def test_presence_of_every_required_file_does_not_clear_fallback(self):
        files, _, oracle = _project()
        expected = oracle['e']
        fallback = controls._coverage(files, expected, tuple(files))
        self.assertFalse(fallback['exact'])
        self.assertEqual((fallback['full_fallbacks'], fallback['missing_files'], fallback['extra_files']), (1, 0, 5))
        wrong_slice = controls._coverage(files, expected, ('clock.py', 'size.py', 'backup.py'))
        self.assertFalse(wrong_slice['exact'])
        self.assertEqual((wrong_slice['missing_files'], wrong_slice['extra_files']), (1, 1))
        self.assertTrue(controls._coverage(files, expected, expected)['exact'])
        self.assertTrue(controls._coverage(files, (), ())['exact'])

    def test_good_grades_and_exact_context_are_separate_gates(self):
        files, problems, oracle = _project()
        record = controls._records(problems, set())[4]
        expected = oracle['e']
        exact = controls._coverage(files, expected, expected)
        fallback = controls._coverage(files, expected, tuple(files))
        good = {'gold': {'primary': {'ok': True}, 'holdout': {'ok': True}},
                'broken': {'primary': {'ok': False}, 'holdout': {'ok': False}},
                'near_miss': {'primary': {'ok': True}, 'holdout': {'ok': False}}}
        surviving_near_miss = {**good, 'near_miss': {'primary': {'ok': True}, 'holdout': {'ok': True}}}
        self.assertTrue(controls._summary((record,), [good], [exact])['screen'])
        self.assertFalse(controls._summary((record,), [good], [fallback])['screen'])
        self.assertFalse(controls._summary((record,), [surviving_near_miss], [exact])['screen'])

    def test_manifest_cannot_bind_another_source_tree(self):
        with self.assertRaisesRegex(p.Invalid, 'wrong project control source'):
            controls.manifest(Path(__file__).parent / 'repair_checks')


if __name__ == '__main__':
    unittest.main()
