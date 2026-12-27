import copy
import unittest

import deep256_campaign_policy as policy
from deep256_panel import Invalid
import test_deep256_campaign_policy as policy_tests


class MinimumScore(unittest.TestCase):
    def setUp(self):
        fixture = policy_tests.Decision()
        fixture.setUp()
        self.manifest, self.panels = fixture.manifest, fixture.panels
        drafts = dict(offers_by_writer=22, suffix_offers_by_writer=22, non_suffix_offers_by_writer=22)
        self.evidence = {}
        for label in policy.MEASURED:
            off = 6 if label.startswith('B') else 0
            self.evidence[label] = dict(drafts=copy.deepcopy(drafts), log_sha256='a'*64,
                placement=dict(expert_slots=9400, experts=10240, pool_workers=13,
                               prefill_max=3072, prefill_nt=8, hits=100, lookups=220-off,
                               pool_misses=120-off, misses=120, offloaded=off,
                               writers_with_misses=10, writers_offloaded=6 if off else 0))

    def evaluate(self):
        return policy.evaluate(policy.guard.MINIMUM, self.panels, self.manifest, self.evidence)

    def test_prefix_and_exact_threshold(self):
        for i, label in enumerate(policy.MEASURED):
            policy.check_minimum(label, dict(list(self.evidence.items())[:i+1]))
        self.assertTrue(self.evaluate()['speed'])
        p = self.evidence['B1']['placement']
        p.update(writers_offloaded=5)
        with self.assertRaises(Invalid):
            self.evaluate()
        p.update(offloaded=6, pool_misses=115, lookups=215, misses=121, writers_offloaded=6)
        with self.assertRaises(Invalid):
            self.evaluate()

    def test_reject_order_capacity_and_unattributed_work(self):
        with self.assertRaises(Invalid):
            policy.check_minimum('B1', {'B1': self.evidence['B1'], 'A1': self.evidence['A1']})
        with self.assertRaises(Invalid):
            policy.check_minimum('A1', self.evidence)
        for field in ('expert_slots', 'experts', 'pool_workers', 'prefill_max', 'prefill_nt'):
            p = self.evidence['B1']['placement']
            p[field] += 1
            with self.assertRaises(Invalid):
                self.evaluate()
            p[field] -= 1
        p = self.evidence['A1']['placement']
        p.update(offloaded=1, writers_offloaded=1, pool_misses=119, lookups=219)
        with self.assertRaisesRegex(Invalid, 'control offload'):
            policy.check_minimum('A1', {'A1': self.evidence['A1']})
        p.update(misses=0, lookups=100, pool_misses=0, writers_with_misses=0, offloaded=0, writers_offloaded=0)
        with self.assertRaises(Invalid):
            self.evaluate()

    def test_reject_false_and_inconsistent_counters(self):
        for field, value in (('hits', True), ('lookups', 1), ('misses', 119),
                             ('pool_misses', -1), ('writers_offloaded', 11)):
            p = self.evidence['B1']['placement']
            old = p[field]
            p[field] = value
            with self.assertRaises(Invalid):
                self.evaluate()
            p[field] = old
        d = self.evidence['A1']['drafts']
        d['offers_by_writer'] = 0
        with self.assertRaises(Invalid):
            self.evaluate()

    def test_loss_instability_and_direction(self):
        win = self.evaluate()
        self.assertTrue(win['eligible'])
        self.assertFalse(win['passed'])
        self.assertGreater(win['contrasts']['B1']['ratio'], 1)
        self.panels['B1']['cases'][0].update(verified=False, primary=False, code='mismatch', answer='c'*64)
        self.assertFalse(self.evaluate()['eligible'])
        self.setUp()
        self.panels['A2']['cases'][0]['answer'] = 'b'*64
        self.assertFalse(self.evaluate()['eligible'])
        self.setUp()
        for label in ('B1', 'B2'):
            self.panels[label]['wall_s'] = 55.
        result = self.evaluate()
        self.assertLess(result['contrasts']['B1']['ratio'], 1)
        self.assertFalse(result['eligible'])

    def test_quality_is_separate_and_repeated(self):
        for label in ('A1', 'A2'):
            for row in self.panels[label]['cases'][:2]:
                row.update(verified=False, primary=False, code='mismatch', answer='c'*64)
        result = self.evaluate()
        self.assertTrue(result['quality'])
        self.assertFalse(result['speed'] or result['passed'])
        self.panels['B2']['cases'][0].update(verified=False, primary=False, code='mismatch', answer='c'*64)
        self.assertFalse(self.evaluate()['quality'])


if __name__ == '__main__':
    unittest.main()
