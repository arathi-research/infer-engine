import unittest
import deep256_split as s
from deep256_panel import Invalid


class Split(unittest.TestCase):
    good = 'R 10 4 3 0 1.0 0 0 | 0 | 1 2 3 7 | | 1 2 3 4\n'
    rejected = 'R 10 4 2 0 1.0 0 0 | 0 | 1 2 3 8 | | 1 2 9\n'

    def test_same_proposal(self):
        a = [s.decode(self.good)]*6
        b = a[:5]+[s.decode(self.rejected)]
        result = s.decision(dict(A1=[a,b],A2=[a,b],B=[a,a]))
        self.assertEqual(result['late'],dict(draft=None,verifier=dict(round=6,slot=3)))
        with self.assertRaises(Invalid):
            s.decision(dict(A1=[a,b],A2=[a,a],B=[a,a]))

    def test_different_proposal(self):
        b = s.decode(self.rejected.replace('3 8','9 8').replace('2 9\n','2 3\n'))
        self.assertEqual(s.compare([s.decode(self.good)],[b]),dict(draft=dict(round=1,slot=3),verifier=None))
        with self.assertRaises(Invalid):
            s.decode(self.rejected.replace('2 9\n','2 3\n'))

    def test_trace_boundary_and_baseline(self):
        block = ['# request prompt 10 df2 0 spec 4\n']+[self.good]*6
        probes = [dict(n=10,schedule=[(10,4,3,0)])]*2
        old = [dict(n=10,schedule=[[10,4,3,0]])]*2
        self.assertEqual(len(s.prefix(block*2,probes,old)[1]),6)
        for lines,reference in ((block,old),(block*2,[dict(n=10,schedule=[])]*2)):
            with self.assertRaises(Invalid):
                s.prefix(lines,probes,reference)
