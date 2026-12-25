import unittest

import deep256_panel as p
import deep256_repeat as repeat


def arm(variants=1):
    rows = [dict(role=role,body=role,answer=str(i % variants) if role=='retry' else 'common',
                 end='stop',ok=role=='aligned',wall_s=1,tps=300,suffix_windows=0,suffix_accepted=0,suffix_offered=0)
            for i in range(repeat.REPEATS) for role in repeat.ROLES]
    return repeat.summarize(rows)


class Repeatability(unittest.TestCase):
    def test_prefix_and_first_difference(self):
        self.assertIsNone(repeat.first_difference([0,2],[0,2]))
        self.assertEqual(repeat.first_difference([2,4],[2,5]),2)
        self.assertEqual(repeat.first_difference([1,2],[1,2,3]),3)
        self.assertEqual(repeat.first_difference([1],[]),1)

    def test_equal_split_has_sixteen_disagreeing_pairs(self):
        result = arm(2)['retry']
        self.assertEqual((result['disagree'],result['pairs']), (16,28))
        self.assertEqual(arm(8)['retry']['disagree'],28)
        self.assertEqual(arm()['retry']['disagree'],0)

    def test_signal_needs_both_controls_and_verified_quality(self):
        self.assertTrue(repeat.decide(arm(2),arm(),arm(3))['stabilization_signal'])
        self.assertFalse(repeat.decide(arm(),arm(),arm(2))['stabilization_signal'])
        self.assertFalse(repeat.decide(arm(2),arm(2),arm(2))['stabilization_signal'])
        loss = arm()
        loss['aligned']['passed'] -= 1
        self.assertFalse(repeat.decide(arm(2),loss,arm(2))['stabilization_signal'])
        loss['retry']['body'] = 'another request'
        with self.assertRaises(p.Invalid):
            repeat.decide(arm(2),loss,arm(2))

    def test_suffix_belongs_to_preceding_prompt(self):
        line = 'strata serve: prompt 241365 tokens = 240006 reused + 1359 read in 628 ms (2162.4 tok/s), 537 generated in 1751 ms (306.7 tok/s), drafts accepted 459 of 488, 6 checkpoints\n'
        suffix = 'strata serve: suffix drafts: 36 windows, 373 of 380 drafts accepted\n'
        rows = [dict(role=role,n=241365,cached=240006,out=537,accepted=459,offered=488) for role in ('retry','writer')]
        log = line*4 + suffix + line
        repeat.attribute(log, rows, True)
        self.assertEqual([r['suffix_windows'] for r in rows], [36,0])
        for invalid, enabled in ((log,False),(line*5,True),(line*5+suffix,True),(line*4+suffix*2+line,True),
                                 (line*4,False),(line*4+line.replace('537 generated','538 generated'),False)):
            with self.assertRaises(p.Invalid):
                repeat.attribute(invalid, rows, enabled)
        repeat.attribute(line*5, rows, False)
        self.assertEqual(sum(r['suffix_windows'] for r in rows),0)
