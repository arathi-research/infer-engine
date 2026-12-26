import copy
import unittest

import deep256_campaign as campaign
import deep256_campaign_stability as stability
from deep256_panel import Invalid


class StabilityTest(unittest.TestCase):
    def setUp(self):
        tasks = campaign.tasks()
        self.manifest = [dict(name='warm')]
        self.manifest += [dict(name=t.name, request='r', render='p', n=100, cap=768) for t in tasks]
        self.manifest += [dict(name='tool0'), dict(name='tool1')]
        rows = [dict(name=t.name, request='r', prompt='p', n=100, out=20, cached=0, thought=0,
                     answer='a'*64, finish='stop', native=dict(prompt_n=100, predicted_n=20, cache_n=0,
                                                               draft_n=10, draft_n_accepted=5),
                     primary=True, verified=True, code='pass',
                     holdout=True if campaign.checks(t) == 2 else None) for t in tasks]
        self.panels = {k: dict(cases=copy.deepcopy(rows)) for k in ('A1', 'B', 'A2')}
        self.writers = copy.deepcopy(rows)
        for row in self.writers:
            row['primary_ok'] = row.pop('primary')
            row.update(event='writer', cap=768, feedback=None)

    def analyze(self):
        return stability.analyze(self.writers, self.panels, self.manifest)

    def test_order_and_warm_rejected(self):
        self.panels['A1']['cases'][0], self.panels['A1']['cases'][1] = (
            self.panels['A1']['cases'][1], self.panels['A1']['cases'][0])
        with self.assertRaises(Invalid):
            self.analyze()
        self.setUp()
        self.writers[0]['name'] = 'warm'
        with self.assertRaises(Invalid):
            self.analyze()

    def test_cache_reasoning_truncation_and_draft_rejected(self):
        for key, value in (('cached', 1), ('thought', 1), ('finish', 'length')):
            self.setUp()
            self.panels['A1']['cases'][0][key] = value
            with self.assertRaises(Invalid):
                self.analyze()
        self.setUp()
        del self.panels['B']['cases'][0]['native']['draft_n']
        del self.panels['B']['cases'][0]['native']['draft_n_accepted']
        with self.assertRaises(Invalid):
            self.analyze()

    def test_hash_drift_without_solve_or_route_drift(self):
        self.panels['A1']['cases'][0]['answer'] = 'b'*64
        result = self.analyze()
        self.assertTrue(result['stable'])
        self.assertEqual(result['serial']['changes']['answer']['tasks'], [self.writers[0]['name']])
        self.assertEqual(result['serial']['changes']['verified']['count'], 0)
        self.assertEqual(result['trigger_stability']['stable_all'], 22)

    def test_holdout_only_does_not_trigger_retry(self):
        i = next(i for i, t in enumerate(campaign.tasks()) if campaign.checks(t) == 2)
        row = self.panels['A1']['cases'][i]
        row.update(holdout=False, verified=False, code='holdout')
        result = self.analyze()
        self.assertTrue(result['stable'])
        self.assertEqual(result['serial']['changes']['holdout']['tasks'], [row['name']])
        self.assertEqual(result['serial']['changes']['route']['count'], 0)
        self.assertEqual(result['trigger_stability']['total_ever_failed'], 0)

    def test_b_only_and_control_drift(self):
        b = self.panels['B']['cases'][0]
        b.update(primary=False, verified=False, code='mismatch')
        result = self.analyze()
        self.assertTrue(result['stable'])
        self.assertEqual(result['treatment']['changes']['route']['tasks'], [b['name']])
        self.panels['A2']['cases'][0].update(primary=False, verified=False, code='syntax')
        result = self.analyze()
        self.assertFalse(result['stable'])
        self.assertEqual(result['serial']['changes']['route']['tasks'], [b['name']])
        self.assertEqual(result['trigger_stability']['stable_ever_failed'], 0)
        self.assertEqual(result['trigger_stability']['total_ever_failed'], 1)
        self.assertEqual(result['treatment']['changes']['route']['count'], 1)

    def test_transfer_neutral_and_original_feedback(self):
        for i, feedback, code in ((0, 'mismatch', 'mismatch'), (16, 'neutral', 'syntax')):
            self.writers[i].update(primary_ok=False, verified=False, feedback=feedback, code=code)
            for panel in self.panels.values():
                panel['cases'][i].update(primary=False, verified=False, code=code)
        result = self.analyze()
        self.assertTrue(result['stable'])
        self.assertEqual(result['trigger_stability']['stable_ever_failed'], 2)


if __name__ == '__main__':
    unittest.main()
