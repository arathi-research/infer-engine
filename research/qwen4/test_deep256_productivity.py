import copy
from types import SimpleNamespace
import unittest

import deep256_productivity as prod


def arm(seconds):
    rows = [dict(name=str(i), seconds=seconds, calls=[dict(role='writer', prompt=str(i), answer='same',
                 end='stop', cap=768, n=240123, out=99, seconds=.5, cached=239999)],
                 checks=[dict(ok=i<6, reason='pass' if i<6 else 'wrong', seconds=.1)]) for i in range(8)]
    return dict(rows=dict(direct=rows, review=copy.deepcopy(rows)), long=dict(fingerprints={}, samples=[]))


class Productivity(unittest.TestCase):
    def test_failed_attempts_still_cost_time(self):
        rows = arm(1)['rows']['direct']
        rows[-1]['seconds'] = 5
        report = prod.summary(rows)
        self.assertEqual(report['verified_per_hour'], 6*3600/12)
        self.assertEqual(report['solved'], 6)

    def test_reviewer_is_advisory_and_retry_is_bounded(self):
        sent = []
        def request(role, prompt, cap):
            sent.append((role,prompt))
            return 'advice' if role == 'reviewer' else 'wrong', dict(role=role,seconds=.1,out=2)
        def grade(task, text):
            self.assertEqual(text,'wrong')
            return dict(ok=False, reason='incorrect result')
        row = prod.repair(SimpleNamespace(name='sample',prompt='fix'), 'review',request,grade)
        self.assertEqual([role for role,_ in sent], ['reviewer','writer','retry'])
        self.assertIn('advice',sent[1][1])
        self.assertIn('incorrect result',sent[2][1])
        self.assertEqual(len(row['checks']),2)
        self.assertEqual(prod.summary([row])['solved'],0)
        self.assertEqual(prod.summary([row])['reviewer_s'],.1)

    def test_rejects_unpaired_or_noisy_win(self):
        self.assertTrue(prod.compare(arm(2),arm(1),arm(2))['passed'])
        self.assertFalse(prod.compare(arm(2),arm(1.9),arm(3))['passed'])
        changed = arm(1)
        changed['rows']['review'][0]['calls'][0]['answer'] = 'other'
        self.assertFalse(prod.compare(arm(2),changed,arm(2))['passed'])
        changed = arm(1)
        changed['rows']['direct'][0]['checks'][0]['ok'] = False
        self.assertFalse(prod.compare(changed,changed,changed)['passed'])

    def test_paired_interval_catches_one_outlier(self):
        trial = arm(2)
        trial['rows']['direct'][0]['seconds'] = .1
        result = prod.compare(arm(2),trial,arm(2))
        self.assertGreater(result['ratio'],1.01)
        self.assertFalse(result['passed'])
        self.assertEqual(result['paired_ci95'][0],1)
