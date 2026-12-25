import unittest
import deep256_fixed_trace as fixed


class FixedTrace(unittest.TestCase):
    def test_interleaving_and_first_difference(self):
        start = '# request prompt 10 df2 0 spec 4\n'
        end = '# request prompt 11 df2 0 spec 4\n'
        row = 'R 10 3 1 0 1.0 0 0 | 0 | 1 2 | | 1 3\n'
        lookup = 'R 10 3 1 1 1.0 2 0 | 0 | 5 6 | 1 2 | 1 3\n'
        def pair(other):
            return fixed.groups([start, row, end, lookup, start, other, end], [{'n':10}]*2)
        self.assertEqual(fixed.first(*pair(lookup))['kind'], 'window')
        self.assertEqual(fixed.first(*pair(row.replace('1 3','1 4'))), dict(kind='verifier', round=1, slot=2))
        self.assertEqual(fixed.first(*pair(row.replace('1 2','1 5')))['kind'], 'draft')
        with self.assertRaises(fixed.p.Invalid):
            fixed.groups([start, row], [{'n':10}])

    def test_matched_draft_requires_exact_terminal_eos(self):
        start = '# request prompt 10 df2 0 spec 4\n'
        end = '# request prompt 11 df2 0 spec 4\n'
        row = 'R 10 3 1 0 1.0 0 0 | 0 | 17 248046 | | 17 248046\n'
        call = dict(n=10, out=3, end='stop')
        for eos in fixed.EOS:
            records = []
            fixed.groups([start, row.replace('248046', eos), end], [call], diagnostics=records)
            self.assertEqual(records, [dict(request=1, round=1, position=10, width=3, accepted=1,
                                            reason='bounded EOS')])
        with self.assertRaises(fixed.p.Invalid):
            fixed.groups([start, row, end], [call])
        for bad, request, reason in (
                ([row.replace('248046', '99')], call, 'unexplained matching draft'),
                ([row], dict(call, out=4), 'unexplained matching draft'),
                ([row], dict(call, end='length'), 'unexplained matching draft'),
                ([row, row], call, 'round after matched EOS'),
                ([row.replace('17 248046 |', '11 248046 |')], call, 'accepted prefix mismatch'),
                ([row.replace('R 10', 'R 12')], call, 'position drift')):
            records = []
            with self.assertRaises(fixed.p.Invalid):
                fixed.groups([start, *bad, end], [request], diagnostics=records)
            self.assertEqual(records[0]['reason'], reason)
            self.assertNotIn('248046', str(records))
    def test_no_claim_when_lookup_not_exercised(self):
        a = dict(distinct=2, lookup=8, passed=0, median_s=1, first={})
        b = dict(a, distinct=1, lookup=0)
        self.assertTrue(fixed.decide([a,b,a])['passed'])
        self.assertFalse(fixed.decide([a,b,b])['passed'])
        self.assertFalse(fixed.decide([a,dict(b, distinct=2),a])['passed'])
