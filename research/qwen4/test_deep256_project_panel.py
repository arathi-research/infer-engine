"""Portable checks of the physical project roster and public-only feedback paths."""
from copy import deepcopy
import json
import unittest

import deep256_campaign as campaign
import deep256_campaign_hard as historical
import deep256_hard_panel as hard
from deep256_panel import Invalid, digest
import deep256_project_controls as controls
import deep256_project_costs as costs
import deep256_project_panel as panel
import deep256_repairs as repairs


class _ByteRenderer:
    def measure(self, request):
        text = json.dumps(request, ensure_ascii=False, sort_keys=True)
        return digest(text), len(text.encode())


class ProjectPanelTests(unittest.TestCase):
    def test_schedule_mirrors_physical_calls_and_deduplicates_equal_local(self):
        bindings = panel.manifest(_ByteRenderer())
        forward = []
        for domain, records in controls.suites().items():
            for record in records:
                name = record.primary.task.name
                forward.extend(((domain, name, 'full'), (domain, name, 'selected')))
                if costs.body(domain, name, 'selected') != costs.body(domain, name, 'local'):
                    forward.append((domain, name, 'local'))
        forward.append(('regression', historical.regression(), 'full'))
        # JSON object ordering does not control physical request order.
        bindings = dict(reversed(tuple(bindings.items())))
        self.assertEqual(list(panel.schedule('S1', bindings)), forward)
        self.assertEqual(list(panel.schedule('S2', bindings)), forward[::-1])

    def test_schedule_rejects_reordered_writers_and_substituted_sentinel(self):
        bindings = panel.manifest(_ByteRenderer())
        reordered = deepcopy(bindings)
        reordered['library'].reverse()
        substituted = deepcopy(bindings)
        name = historical.regression()
        substituted['regression'][0]['name'] = next(t.name for t in campaign.tasks()[:16] if t.name != name)
        extra_role = deepcopy(bindings)
        extra_role['regression'][0]['local'] = extra_role['regression'][0]['full']
        split_render = deepcopy(bindings)
        entry = split_render['telemetry'][0]
        entry['local'] = dict(entry['selected'], render=digest('inconsistent rendering'))
        for invalid in (reordered, substituted, extra_role, split_render):
            with self.subTest(case=invalid['regression'][0]['name']), self.assertRaises(Invalid):
                panel.schedule('S1', invalid)

    def test_only_public_failure_on_a_first_full_or_selected_call_revises(self):
        for role, retry in (('full', 'full_retry'), ('selected', 'selected_retry')):
            self.assertEqual(panel._retry(role, False), retry)
            self.assertIsNone(panel._retry(role, True))
            self.assertIsNone(panel._retry(retry, False))
        self.assertIsNone(panel._retry('local', False))

    def test_project_feedback_has_the_first_routes_context_and_no_local_revision(self):
        record = controls.suites()['library'][0]
        name = record.primary.task.name
        previous = f'```python\n{record.primary.broken.rstrip()}\n```'
        reason = repairs.MISMATCH
        for base in ('full', 'selected'):
            role = base + '_retry'
            request = panel.body('library', name, role, previous, reason)
            self.assertEqual(request, costs.body('library', name, base, previous, reason))
            self.assertNotEqual(request, panel.body('library', name, base))
        for role, answer, feedback in (('full_retry', None, None), ('selected_retry', previous, None),
                                       ('local', previous, reason), ('local_retry', previous, reason),
                                       ('selected_retry', previous, 'independent failure')):
            with self.subTest(role=role), self.assertRaises(Invalid):
                panel.body('library', name, role, answer, feedback)

    def test_sentinel_is_the_original_full_history_and_its_own_public_revision(self):
        name = historical.regression()
        request = panel.body('regression', name, 'full')
        self.assertEqual(request, hard.body('regression', name, 'full'))
        self.assertGreater(len(request['messages']), 1)
        self.assertFalse(request['cache_prompt'])
        previous = '```python\ndef replacement():\n    return None\n```'
        reason = 'Expected a short replacement function.'
        self.assertEqual(panel.body('regression', name, 'full_retry', previous, reason),
                         hard.body('regression', name, 'eager_retry', previous, reason))
        for role, answer, feedback in (('selected', None, None), ('local', None, None),
                                       ('selected_retry', previous, reason), ('eager_retry', previous, reason)):
            with self.subTest(role=role), self.assertRaises(Invalid):
                panel.body('regression', name, role, answer, feedback)


if __name__ == '__main__':
    unittest.main()
