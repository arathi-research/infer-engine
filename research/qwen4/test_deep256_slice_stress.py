"""Portable checks on the real projects, before using the serving tokenizer."""
import ast
from collections import Counter
import re
import unittest

import deep256_project_controls as controls
import deep256_project_costs as costs
import deep256_slice_stress as stress


_FILES = re.compile(r'^--- BEGIN PROJECT FILE: (.+) ---$', re.M)


def _names(files):
    return Counter(stmt.targets[0].id for source in files.values() for stmt in ast.parse(source).body)


class SliceStressTests(unittest.TestCase):
    def test_exact_membership_and_unchanged_target_in_valid_snapshots(self):
        for domain, records in controls.suites().items():
            original = controls.files(domain)
            variants, _ = stress._variants(original, records)
            self.assertEqual(tuple(variants['permuted']), tuple(reversed(original)))
            self.assertEqual(variants['permuted'], original)
            for i, record in enumerate(records):
                task = record.primary.task
                local = costs.body(domain, task.name, 'local')
                required = set(controls.required(domain, task.name))
                self.assertEqual(not required, i < 2)
                for label in ('original', 'permuted', 'grown_4x', 'grown_16x'):
                    with self.subTest(domain=domain, task=i, variant=label):
                        files = variants[label]
                        chosen, full, selected = stress._bodies(domain, record, files, local)
                        self.assertEqual(chosen, required)
                        self.assertEqual(set(_FILES.findall(selected['messages'][0]['content'])), required)
                        self.assertEqual(tuple(_FILES.findall(full['messages'][0]['content'])), tuple(files))
                        self.assertEqual(selected == local, not required)
                        self.assertEqual(costs.body(domain, task.name, 'local', files=files), local)

    def test_growth_clones_meaningful_policy_groups_with_consistent_symbols(self):
        for domain, records in controls.suites().items():
            original = controls.files(domain)
            variants, _ = stress._variants(original, records)
            names = _names(original)
            for multiplier in (4, 16):
                files = variants[f'grown_{multiplier}x']
                self.assertEqual(len(files), multiplier * len(original))
                self.assertEqual(tuple(files.items())[:len(original)], tuple(original.items()))
                self.assertEqual(len(_names(files)), multiplier * len(names))
                for group in range(1, multiplier):
                    prefix = f'POLICY_GROUP{group}_'
                    for filename, text in original.items():
                        clone = ast.parse(files[f'group{group}_{filename}'])
                        for node in ast.walk(clone):
                            if isinstance(node, ast.Name):
                                self.assertTrue(node.id.startswith(prefix))
                                node.id = node.id.removeprefix(prefix)
                        self.assertEqual(ast.dump(clone), ast.dump(ast.parse(text)))

    def test_collision_and_deleted_dependency_both_charge_the_entire_snapshot(self):
        for domain, records in controls.suites().items():
            original = controls.files(domain)
            variants, witness = stress._variants(original, records)
            collision, missing = variants['collision'], variants['missing_transitive']
            expected = _names(original)
            added = list((_names(collision) - expected).elements())
            removed = list((expected - _names(missing)).elements())
            self.assertEqual(len(added), 1)
            self.assertEqual(added, removed)
            self.assertEqual(expected[removed[0]], 1)
            self.assertNotIn(removed[0], _names(missing))
            self.assertEqual({name: collision[name] for name in original}, original)
            self.assertEqual(tuple(missing), tuple(original))
            self.assertEqual(sum(missing[name] != original[name] for name in original), 1)
            instructions = records[witness].primary.task.prompt
            self.assertNotIn(removed[0], re.findall(r'\b\w+\b', instructions))
            self.assertTrue(any(re.search(rf'\b{stmt.targets[0].id}\b', instructions)
                                and any(isinstance(node, ast.Name) and node.id == removed[0]
                                        for node in ast.walk(stmt.value))
                                for text in missing.values() for stmt in ast.parse(text).body))
            for label in ('collision', 'missing_transitive'):
                for i, record in enumerate(records):
                    with self.subTest(domain=domain, task=i, variant=label):
                        files = variants[label]
                        local = costs.body(domain, record.primary.task.name, 'local')
                        chosen, full, selected = stress._bodies(domain, record, files, local)
                        self.assertEqual(chosen, set(files))
                        self.assertEqual(selected, full)
                        self.assertNotEqual(selected, local)


if __name__ == '__main__':
    unittest.main()
