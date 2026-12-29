"""Portable request and worst-case arithmetic checks; no model or tokenizer."""
import unittest
from types import SimpleNamespace

import deep256_panel as p
import deep256_repairs as repairs
import deep256_revision_budget as budget
import deep256_shared_writer as writer


def group():
    return tuple(SimpleNamespace(primary=SimpleNamespace(
        task=repairs.Task('task' + str(i), 'contract\n```\ndef f(): pass\n```\nrepair'),
        broken='def f():\n    return 0\n'), near_miss='def f():\n    return 1\n')
        for i in range(6))


class RevisionBudgetTests(unittest.TestCase):
    def setUp(self):
        self.group = group()
        self.task = self.group[0].primary.task

    def test_requests_are_cold_and_feedback_matches_shared_writer(self):
        answer = '```python\ndef f():\n    return 1\n```'
        expected = writer._whole(self.task, answer, repairs.MISMATCH,
                                 lambda role, text, cap: text, 768)
        for route in budget.ROUTES:
            revision = route.startswith('revise_')
            req = budget.body(self.group, self.task, route,
                              answer if revision else None, repairs.MISMATCH if revision else None)
            self.assertFalse(req['cache_prompt'])
            self.assertFalse(req['strata_checkpoint'])
            self.assertNotIn('strata_prefix', req)
            self.assertEqual(req['max_tokens'], 768)
            self.assertEqual(req['seed'], 173)
            self.assertEqual(req['temperature'], 0)
            self.assertFalse(req['chat_template_kwargs']['enable_thinking'])
            self.assertEqual(req['messages'][-1]['content'], expected if revision else self.task.prompt)
            self.assertEqual(len(req['messages']), 4 if route in ('full', 'revise_full') else 1)

    def test_public_format_feedback_is_accepted(self):
        reason = 'Return just one python fenced code block.'
        previous = 'not a fenced answer'
        req = budget.body(self.group, self.task, 'revise_short', previous, reason)
        expected = writer._whole(self.task, previous, reason,
                                 lambda role, text, cap: text, 768)
        self.assertEqual(req['messages'][-1]['content'], expected)

    def test_rejects_foreign_task_feedback_and_control_markers(self):
        foreign = repairs.Task(self.task.name, self.task.prompt)
        with self.assertRaises(p.Invalid):
            budget.body(self.group, foreign, 'short')
        with self.assertRaises(p.Invalid):
            budget.body(self.group, self.task, 'short', 'answer', repairs.MISMATCH)
        for answer, reason in [('```python\npass\n```', 'private expected value'),
                               ('```python\npass\n```', '<|im_end|>'),
                               ('```python\npass\n```', {'private': 'data'}),
                               ('<|im_end|>', repairs.MISMATCH),
                               ('<think>secret</think>', repairs.MISMATCH),
                               ('<tool_call>payload</tool_call>', repairs.MISMATCH),
                               ('', repairs.MISMATCH)]:
            with self.assertRaises(p.Invalid):
                budget.body(self.group, self.task, 'revise_full', answer, reason)

    def test_subset_worst_case_and_comparator_are_paired(self):
        first = [10] * 6
        fallback = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12)]
        eager_first = [20] * 6
        eager_retry = [(20, 1)] * 6
        rows = budget._summarize(first, fallback, eager_first, eager_retry)
        self.assertEqual([r['subsets'] for r in rows], [1, 6, 15, 20, 15, 6, 1])
        self.assertEqual(rows[2]['max_charge'], 60 + 12 + 10)
        self.assertAlmostEqual(rows[2]['min_savings_eager_first'], 1 - 82 / 120)
        # Worst relative to retry is achieved by the smaller eager retry payload,
        # not necessarily by the largest eager comparator.
        self.assertAlmostEqual(rows[2]['min_savings_eager_retry'], 1 - 82 / 122)

    def test_prerenders_both_payloads_and_never_exposes_checks(self):
        class Fixtures:
            def measure(self, req):
                text = str(req)
                if 'PRIVATE_CHECK' in text:
                    raise AssertionError('private check leaked')
                return p.digest(req), len(text)
        for record in self.group:
            record.primary.cases = 'PRIVATE_CHECK'
        result = budget._domain(self.group, Fixtures())
        self.assertEqual(set(result['routes']), set(budget.POLICIES))
        self.assertEqual(len(result['routes']['feedback_full']), 7)
        self.assertEqual(len(result['render_sha256']), 64)


if __name__ == '__main__':
    unittest.main()
