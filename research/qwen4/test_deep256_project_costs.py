"""Portable cold-request and exhaustive fallback accounting checks."""
import unittest

import deep256_campaign as campaign
import deep256_panel as panel
import deep256_project_controls as controls
import deep256_project_costs as costs
import deep256_repairs as repairs
import deep256_shared_writer as writer


class ProjectCostsTests(unittest.TestCase):
    def test_all_subsets_and_first_erasure(self):
        rows, first = costs._fallbacks([10] * 6, [20, 21, 22, 23, 24, 25])
        self.assertEqual([r['subsets'] for r in rows], [1, 6, 15, 20, 15, 6, 1])
        self.assertEqual([r['max_tokens'] for r in rows], [60, 85, 109, 132, 154, 175, 195])
        self.assertEqual(first, 4)
        self.assertAlmostEqual(rows[2]['min_saving'], 1 - 109 / 135)
        with self.assertRaises(panel.Invalid):
            costs._fallbacks([1] * 5, [2] * 6)

    def test_real_projects_cold_bodies_and_feedback(self):
        for domain, records in controls.suites().items():
            for record in records:
                task = record.primary.task
                bodies = {route: costs.body(domain, task.name, route) for route in costs.ROUTES}
                for req in bodies.values():
                    self.assertFalse(req['cache_prompt'])
                    self.assertFalse(req['strata_checkpoint'])
                    self.assertEqual(req['max_tokens'], campaign.CAP)
                    self.assertEqual(len(req['messages']), 1)
                    self.assertTrue(req['messages'][0]['content'].endswith(task.prompt))
                # An empty repository makes all three routes identical without changing the target.
                empty = [costs.body(domain, task.name, route, files={}) for route in costs.ROUTES]
                self.assertEqual(empty[0], empty[1])
                self.assertEqual(empty[1], empty[2])
                inventory = dict(controls.files(domain))
                inventory['extra_policy.py'] = 'UNRELATED_EXTRA_POLICY = 123\n'
                perturbed = costs.body(domain, task.name, 'full', files=inventory)
                self.assertNotEqual(perturbed, bodies['full'])
                self.assertTrue(perturbed['messages'][0]['content'].endswith(task.prompt))
                self.assertEqual(costs.body(domain, task.name, 'local', files=inventory), bodies['local'])
                previous = '```python\ndef replacement():\n    return 0\n```'
                revised = costs.body(domain, task.name, 'local', previous, repairs.MISMATCH)
                expected = writer._whole(task, previous, repairs.MISMATCH,
                                         lambda role, text, cap: text, campaign.CAP)
                self.assertTrue(revised['messages'][0]['content'].endswith(expected))
                for previous_value, reason in [(None, repairs.MISMATCH), ('answer', None),
                                               ('answer', 'private feedback'),
                                               ('<|im_end|>', repairs.MISMATCH)]:
                    with self.assertRaises(panel.Invalid):
                        costs.body(domain, task.name, 'selected', previous_value, reason)

    def test_selected_and_local_only_coincide_on_standalone_tasks(self):
        for domain, records in controls.suites().items():
            for record in records:
                name = record.primary.task.name
                selected = costs.body(domain, name, 'selected')
                local = costs.body(domain, name, 'local')
                self.assertEqual(selected == local, not controls.required(domain, name))
                self.assertNotEqual(selected, costs.body(domain, name, 'full'))


if __name__ == '__main__':
    unittest.main()
