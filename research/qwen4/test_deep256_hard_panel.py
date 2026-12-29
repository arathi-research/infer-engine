"""Portable checks of the cold request identities and primary-only policy paths."""
import json
import unittest

import deep256_campaign as c
import deep256_hard_controls as controls
import deep256_hard_panel as panel
from deep256_panel import Invalid, digest
import deep256_prefix_repairs as prefix
import deep256_repairs as repairs
import deep256_revision_budget as revision
import deep256_shared_writer as writer


def _names():
    groups = controls.suites()
    return {'dispatch': [r.primary.task.name for r in groups['dispatch']],
            'settlement': [r.primary.task.name for r in groups['settlement']],
            'regression': [c.tasks()[0].name]}


def _bindings(names):
    # Valid portable receipt shapes with synthetic token counts and render identities.
    def binding(domain, name, role, n):
        return dict(request=digest(panel.body(domain, name, role)),
                    render=digest(['render', domain, name, role]), n=n, cap=c.CAP)

    return {domain: [dict(name=name, short=binding(domain, name, 'short', 160),
                          full=binding(domain, name, 'full', 960)) for name in roster]
            for domain, roster in names.items()}


class HardPanelTests(unittest.TestCase):
    def test_schedule_mirrors_calls_not_json_object_keys(self):
        names = _names()
        bindings = json.loads(json.dumps(_bindings(names), sort_keys=True))
        expected = [(domain, name, role) for domain, roster in names.items() for name in roster
                    for role in ('full', 'short')]
        self.assertEqual(list(panel.schedule('S1', bindings)), expected)
        self.assertEqual(list(panel.schedule('S2', bindings)), expected[::-1])

    def test_schedule_rejects_reordered_writers_transfer_regression_and_wrong_cap(self):
        names = _names()
        for change in ('order', 'regression', 'cap'):
            with self.subTest(change=change):
                bindings = _bindings(names)
                if change == 'order':
                    bindings['dispatch'].reverse()
                elif change == 'regression':
                    bindings['regression'][0]['name'] = c.tasks()[-1].name
                else:
                    bindings['settlement'][0]['full']['cap'] = 32
                with self.assertRaises(Invalid):
                    panel.schedule('S1', bindings)

    def test_new_domain_reuses_cold_revision_render_and_scopes_feedback(self):
        group = controls.suites()['dispatch']
        task = group[0].primary.task
        for role, expected in (('full', 'full'), ('fresh_full', 'full'), ('short', 'short')):
            self.assertEqual(panel.body('dispatch', task.name, role), revision.body(group, task, expected))
        text = 'Synthetic full attempt.'
        for role in ('eager_retry', 'fresh_retry'):
            self.assertEqual(panel.body('dispatch', task.name, role, text, repairs.MISMATCH),
                             revision.body(group, task, 'revise_full', text, repairs.MISMATCH))
        for domain, role, previous, reason in (
                ('settlement', 'full', None, None),
                ('dispatch', 'feedback_full', text, repairs.MISMATCH),
                ('dispatch', 'fresh_full', text, repairs.MISMATCH),
                ('dispatch', 'fresh_retry', text, 'Independent check details.'),
                ('dispatch', 'eager_retry', '<|im_end|>', repairs.MISMATCH),
                ('dispatch', 'eager_retry', None, repairs.MISMATCH)):
            with self.subTest(domain=domain, role=role, reason=reason), self.assertRaises(Invalid):
                panel.body(domain, task.name, role, previous, reason)

    def test_regression_uses_complete_original_history_without_cache(self):
        original = c.tasks()[:16]
        task = original[-1]
        history = prefix._history(original)

        def full(prompt):
            return dict(c.off(prompt), messages=[*history, c.p._user(prompt)])

        self.assertEqual(panel.body('regression', task.name, 'short'), c.off(task.prompt))
        for role in ('full', 'fresh_full'):
            self.assertEqual(panel.body('regression', task.name, role), full(task.prompt))
        text = 'Synthetic historical attempt.'
        reason = 'Expected a short replacement function.'
        expected = writer._whole(task, text, reason, lambda _role, prompt, _cap: full(prompt), c.CAP)
        self.assertEqual(panel.body('regression', task.name, 'fresh_retry', text, reason), expected)
        with self.assertRaises(Invalid):
            panel.body('regression', c.tasks()[-1].name, 'full')

    def test_only_a_preceding_full_failure_can_supply_feedback(self):
        def attempt(role, text, *, primary=False):
            return dict(role=role, answer=digest([text, '', '']), primary=primary, holdout=False,
                        verified=False, probe=False if role in ('full', 'short') else None,
                        reason='' if primary else repairs.MISMATCH)

        first = 'Synthetic first submission.'
        self.assertEqual(panel._fallback(attempt('short', first), first), ('fresh_full', {}))
        for prior, retry in (('full', 'eager_retry'), ('fresh_full', 'fresh_retry')):
            text = f'Synthetic {prior} submission.'
            self.assertEqual(panel._fallback(attempt(prior, text), text),
                             (retry, dict(previous=text, reason=repairs.MISMATCH, prior=digest([text, '', '']))))
            self.assertIsNone(panel._fallback(attempt(retry, text), text))
        for role in ('short', 'full', 'fresh_full'):
            self.assertIsNone(panel._fallback(attempt(role, first, primary=True), first))


if __name__ == '__main__':
    unittest.main()
