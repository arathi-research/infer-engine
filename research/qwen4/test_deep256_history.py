import unittest

import deep256_history as history
import deep256_panel as p


class History(unittest.TestCase):
    def test_only_probe_output_can_change(self):
        base = dict(role='retry',prompt='fixed',cap=1536,n=241365,cached=240006,answer='first',out=512,end='stop')
        changed = dict(base,answer='second',out=537)
        with self.assertRaises(p.Invalid):
            history.match(changed,base)
        history.match(changed,base,probe=True)
        for k in ('role','prompt','cap','n','cached'):
            with self.subTest(field=k), self.assertRaises(p.Invalid):
                history.match(dict(changed,**{k:0}),base,probe=True)

    def test_order_signal_requires_both_controls_and_equal_early_probes(self):
        a = dict(answer='a',end='stop',schedule=[(10,4,3,0)])
        b = dict(a,answer='b')
        changed = dict(a,schedule=[(10,4,3,1)])
        result = history.decide(dict(A1=[a,b], B=[a,a], A2=[a,b]))
        self.assertTrue(result['order_signal'])
        for trial, right in (([b,a],[a,b]),([a,a],[a,a])):
            result = history.decide(dict(A1=[a,b], B=trial, A2=right))
            self.assertFalse(result['matched'] or result['order_signal'])
        result = history.decide(dict(A1=[a,a], B=[a,changed], A2=[a,a]))
        self.assertTrue(result['matched'])
        self.assertFalse(result['order_signal'])
        self.assertEqual(result['late']['first_choice_difference'],1)
        acceptance = history.contrast(a,dict(a,schedule=[(10,4,1,0)]))
        self.assertIsNone(acceptance['first_choice_difference'])
        self.assertEqual(acceptance['first_round_difference'],1)

    def test_trace_keeps_only_aligned_metadata(self):
        header = '# request prompt 241365 df2 0 spec 4\n'
        other = '# request prompt 240865 df2 0 spec 4\n'
        first = 'R 241365 4 2 0 11.6 0 0 | omitted | 12345\n'
        second = 'R 241368 6 5 1 11.6 5 7 | omitted | 67890\n'
        target = [header,first,second]
        block = target + [other,first] + target
        receipt = dict(n=241365,accepted=7,offered=8,suffix_windows=1,suffix_offered=5,suffix_accepted=5)
        pair = [receipt,receipt]
        self.assertEqual(history.schedules(block+[other,'partial'],pair),
                         [[(241365,4,2,0),(241368,6,5,1)]]*2)
        for invalid in (block, target+[other], block[:-1]+[other], block+[header],
                        block[:-1]+[second.replace('241368','241369'),other],
                        block[:-1]+[second.replace('5 1','5 0'),other], block+['R truncated',other]):
            with self.assertRaises(p.Invalid):
                history.schedules(invalid,pair)
        with self.assertRaises(p.Invalid):
            history.schedules(block+[other],[receipt,dict(receipt,suffix_accepted=4)])
