import copy
import json
import unittest

import deep256_campaign as campaign
import deep256_campaign_pairs as pairs
from deep256_panel import Invalid


class PairsTest(unittest.TestCase):
    def setUp(self):
        tasks = campaign.tasks()
        self.manifest = [dict(name='warm', request='warm', render='warm', n=100, cap=32)]
        self.manifest += [dict(name=t.name, request='r'+str(i), render='p'+str(i), n=100, cap=768)
                          for i, t in enumerate(tasks)]
        self.manifest += [dict(name='tool'+str(i), request='tool'+str(i), render='tool'+str(i), n=100, cap=192)
                          for i in range(2)]
        def row(binding, name, finish):
            return dict(name=name, request=binding['request'], prompt=binding['render'], n=100, out=20,
                        cached=0, thought=0, answer='a'*64, finish=finish,
                        native=dict(prompt_n=100, predicted_n=20, cache_n=0), queue_s=0, ttft_s=1., reply_s=1.5, verdict_s=2.)
        cases = []
        for t, b in zip(tasks, self.manifest[1:23]):
            r = row(b, t.name, 'stop')
            r.update(primary=True, verified=True, code='pass',
                     holdout=True if campaign.checks(t) == 2 else None)
            cases.append(r)
        panel = dict(cases=cases, warm=row(self.manifest[0], 'warm', 'stop'),
                     tool=row(self.manifest[23], 'tool', 'tool_calls'), wall_s=50., tool_s=1.)
        self.panels = {k: copy.deepcopy(panel) for k in pairs.ORDER}

    def compare(self):
        return pairs.compare(self.panels, self.manifest)

    def fail_case(self, label, i):
        self.panels[label]['cases'][i].update(primary=False, verified=False, code='mismatch')

    def test_equal_counts_different_tasks_and_no_discordance(self):
        self.fail_case('M1', 0)
        self.fail_case('M2', 1)
        result = self.compare()
        self.assertEqual(result['arms']['M1']['verified'], result['arms']['M2']['verified'])
        self.assertEqual(result['within']['M']['verified']['count'], 2)
        self.assertIsNone(result['contrasts']['M_vs_N']['exact_two_sided_p'])
        json.dumps(result, allow_nan=False)

    def test_discordance_both_directions_and_exact_probability(self):
        for i in range(10):
            self.panels['M1']['cases'][i]['answer'] = 'b'*64
        self.panels['N1']['cases'][10]['answer'] = 'c'*64
        c = self.compare()['contrasts']['M_vs_N']
        self.assertEqual((c['categories']['only_first']['count'], c['categories']['only_second']['count']), (10, 1))
        self.assertEqual(c['signed_difference'], 9)
        self.assertAlmostEqual(c['exact_two_sided_p'], 24/2048)
        self.assertFalse(c['screen_signal'])

    def test_screen_and_loss(self):
        for i in range(2):
            self.panels['M1']['cases'][i]['answer'] = 'b'*64
        self.assertTrue(self.compare()['contrasts']['M_vs_N']['screen_signal'])
        self.fail_case('N1', 2)
        c = self.compare()['contrasts']['M_vs_N']
        self.assertFalse(c['screen_signal'])
        self.assertTrue(c['lower_answer_drift_with_losses'])
        self.assertEqual(c['losses']['count'], 1)

    def test_gain_requires_both_replicas_and_no_reference_solve(self):
        self.fail_case('M1', 0)
        self.fail_case('N1', 0)
        self.fail_case('M1', 1)
        self.fail_case('M2', 1)
        result = self.compare()['contrasts']['M_vs_N']
        self.assertEqual(result['gains']['tasks'], [self.manifest[2]['name']])
        self.assertEqual(result['losses']['tasks'], [self.manifest[1]['name']])

    def test_reject_a_panel_shorter_than_its_serial_work(self):
        self.panels['N1']['wall_s'] = 40
        with self.assertRaisesRegex(Invalid, 'clock'):
            self.compare()

    def test_reject_bad_evidence(self):
        for label, index, field, value in [('M1', 0, 'cached', 1), ('N2', 10, 'finish', 'length'),
                                           ('S2', 3, 'request', 'wrong')]:
            self.setUp()
            self.panels[label]['cases'][index][field] = value
            with self.assertRaises(Invalid):
                self.compare()
        self.setUp()
        self.panels['S1']['tool']['native']['cache_n'] = 1
        with self.assertRaises(Invalid):
            self.compare()
        self.setUp()
        self.manifest[2]['request'] = self.manifest[1]['request']
        with self.assertRaises(Invalid):
            self.compare()


if __name__ == '__main__':
    unittest.main()
