"""Portable hard-panel cold budget arithmetic and request checks."""
import unittest
from types import SimpleNamespace

import deep256_hard_budget as budget
import deep256_panel as p
import deep256_repairs as repairs


def group():
    return tuple(SimpleNamespace(primary=SimpleNamespace(
        task=repairs.Task('task' + str(i), 'contract\n```\ndef f(): pass\n```\nrepair'),
        broken='def f():\n    return 0\n', cases='PRIVATE_CHECK'),
        near_miss='def f():\n    return 1\n') for i in range(6))


class HardBudgetTests(unittest.TestCase):
    def test_exact_assignments_and_dependency_relaxation(self):
        rows = budget._summarize([10] * 6, [1, 100, 100, 100, 100, 100],
                                 [(1, 20)] + [(2, 3)] * 5)
        self.assertEqual([r['assignments'] for r in rows[:4]], [1, 6, 27, 80])
        self.assertEqual(sum(r['assignments'] for r in rows), 4 ** 6)
        self.assertEqual(rows[2]['max_fixed_payload_charge'], 260)
        # The sixth call can be a retry on one of the five expensive fresh
        # calls. The 20-token retry still needs the 1-token fresh call first.
        worst_valid = 6 * 10 + 5 * 100 + 3
        self.assertEqual(rows[6]['max_fixed_payload_charge'], worst_valid)
        self.assertEqual(rows[6]['dependency_relaxed_upper_charge'], 580)
        self.assertAlmostEqual(rows[6]['min_savings_eager_first'], 1 - worst_valid / 501)
        self.assertEqual(rows[12]['assignments'], 2 ** 6)

    def test_order_does_not_change_bound_or_exact_charge(self):
        retry = [(1, 10), (7, 8), (2, 3), (4, 5), (1, 1), (6, 9)]
        a = budget._summarize([1] * 6, [20] * 6, retry)
        b = budget._summarize([1] * 6, [20] * 6, retry[::-1])
        self.assertEqual(a, b)

    def test_invalid_dimensions_rejected(self):
        for retry in ([(1, 2)] * 5, [(1, 2)] * 5 + [(1, 0)],
                      [(1, 2)] * 5 + [(True, 2)]):
            with self.assertRaises(p.Invalid):
                budget._summarize([1] * 6, [2] * 6, retry)

    def test_render_uses_no_checks_and_is_cold(self):
        class Fixtures:
            def measure(self, req):
                self.assert_request(req)
                return p.digest(req), len(str(req))

            def assert_request(self, req):
                if 'PRIVATE_CHECK' in str(req) or req['cache_prompt'] or req['strata_checkpoint']:
                    raise AssertionError('unsafe request')

        result = budget._domain(group(), Fixtures())
        self.assertEqual(len(result['render_sha256']), 64)
        self.assertEqual(len(result['fixed_retry_upper_per_task']), 6)
        self.assertEqual(len(result['by_extra_calls']), 13)
        self.assertIsInstance(result['screen'], bool)


if __name__ == '__main__':
    unittest.main()
