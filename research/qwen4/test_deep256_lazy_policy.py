import unittest

from deep256_lazy_policy import project
from deep256_panel import Invalid


class LazyPolicy(unittest.TestCase):
    def setUp(self):
        self.direct = dict(name='example', primary=False, holdout=None, verified=False, finish='stop',
                           n=40, cached=10, out=9, verdict_s=3)
        self.writer = dict(role='writer', end='stop', cap=768, n=200, cached=100, out=10, answer='a', seconds=4)
        self.retry = dict(self.writer, role='retry', n=240, cached=180, answer='b', seconds=6)
        self.full = dict(name='example', mode='direct', calls=[self.writer, self.retry], seconds=15,
                         checks=[dict(ok=False, seconds=1), dict(ok=True, seconds=2)])

    def test_solved_retry_is_not_a_third_call(self):
        # The two seconds of unassigned row time remain. Neither routed prompt gets cache credit.
        self.assertEqual(project(self.full, self.direct),
                         dict(baseline_ok=True, routed_ok=False, fallback=True, baseline_tokens=160,
                              routed_tokens=240, baseline_s=15, routed_s=10))

    def test_primary_pass_hidden_failure_does_not_escalate(self):
        self.direct.update(primary=True, holdout=False)
        hidden = [dict(answer='a', ok=False), dict(answer='b', ok=True)]
        self.assertEqual(project(self.full, self.direct, hidden),
                         dict(baseline_ok=True, routed_ok=False, fallback=False, baseline_tokens=160,
                              routed_tokens=40, baseline_s=15, routed_s=3))
        hidden[1]['ok'] = False
        self.assertFalse(project(self.full, self.direct, hidden)['baseline_ok'])

    def test_repository_writer_needs_its_own_holdout(self):
        self.direct.update(holdout=True)
        self.full.update(calls=[self.writer], checks=[dict(ok=True, seconds=1)], seconds=6)
        for ok in (True, False):
            with self.subTest(ok=ok):
                result = project(self.full, self.direct, [dict(answer='a', ok=ok)])
                self.assertEqual(result, dict(baseline_ok=ok, routed_ok=ok, fallback=True, baseline_tokens=100,
                                              routed_tokens=240, baseline_s=6, routed_s=9))

    def test_holdouts_bound_by_attempt_even_when_public_check_failed(self):
        self.direct.update(holdout=False)
        a, b = dict(answer='a', ok=True), dict(answer='b', ok=True)
        for hidden in (None, [a], [b, a], [b, b], [a, a], [dict(a, ok=1), b]):
            with self.subTest(hidden=hidden), self.assertRaises(Invalid):
                project(self.full, self.direct, hidden)

    def test_malformed_or_truncated_history(self):
        first, last = self.full['checks']
        for change in (dict(name='other'), dict(calls=[self.writer], checks=[first]), dict(checks=[last, last]),
                       dict(calls=[self.retry, self.writer]), dict(checks=[first]),
                       dict(calls=[self.writer, self.retry, self.retry], checks=[first, first, last]),
                       dict(calls=[dict(self.writer, end='length'), self.retry]),
                       dict(calls=[self.writer, dict(self.retry, end='length')])):
            with self.subTest(change=change), self.assertRaises(Invalid):
                project(dict(self.full, **change), self.direct)

    def test_invalid_direct_observations(self):
        for change in (dict(primary=0), dict(verified=True), dict(finish='length'), dict(n=True),
                       dict(cached=-1), dict(out=769), dict(verdict_s=float('inf'))):
            with self.subTest(change=change), self.assertRaises(Invalid):
                project(self.full, dict(self.direct, **change))

    def test_impossible_costs(self):
        for row, key, value in ((self.full, 'seconds', 8), (self.full, 'seconds', 12),
                                (self.retry, 'seconds', float('nan')), (self.full['checks'][1], 'seconds', -1),
                                (self.writer, 'n', 0), (self.retry, 'cached', 241)):
            old = row[key]
            row[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(Invalid):
                project(self.full, self.direct)
            row[key] = old
        with self.assertRaises(Invalid):
            project(dict(self.full, seconds=1e308), dict(self.direct, verdict_s=1e308))


if __name__ == '__main__':
    unittest.main()
