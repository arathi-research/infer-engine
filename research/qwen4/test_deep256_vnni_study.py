import unittest
from deep256_panel import Invalid
import deep256_vnni_study as study


class Instructions(unittest.TestCase):
    def test_require_both_nonsaturating_symbols_and_real_fallback(self):
        def body(name, insn):
            return f'000f <{study.SYMBOL}{name}(int)>:\n' + ''.join(
                f' 12:\tc4 82 02 12\t{op} ymm0,ymm1,ymm7\n' for op in ('vpmaddubsw', 'vfmadd132ps', insn))
        baseline = body('opt', 'vpmaddwd')+body('x4_avx2', 'vpmaddwd')
        alternate = body('vnni', 'vpdpwssd')+body('x4_vnni', '{vex} vpdpwssd')
        self.assertEqual(study.disassembly(baseline+alternate, candidate=True)['x4_vnni']['dpwssd'], 1)
        for malformed in (baseline, baseline+alternate.replace('vpdpwssd', 'vpdpwssds', 1),
                          baseline+alternate.replace('c4 82', '62 82'),
                          baseline+alternate.replace('c4 82 02 12\t{vex}', '62 82 02 12\t{evex}'),
                          baseline.replace('vpmaddwd', 'vpdpwssd')+alternate):
            with self.assertRaises(Invalid):
                study.disassembly(malformed, candidate=True)


class Timings(unittest.TestCase):
    def setUp(self):
        self.data = []
        for i in range(17):
            for side, name in enumerate(study.ARMS):
                row = dict(selected='vnni' if side == 1 else 'avx2', call_count_checked=False,
                           pool_seconds=.0009 if side == 1 else .001, pool_secondary=[[.01]*8 for _ in range(2)],
                           down_seconds=[[[.01]*8 for _ in range(2)] for _ in range(2)])
                self.data.append(dict(index=i, arm=side, name=name, native=row))

    def test_slow_e_core_veto_and_control_drift(self):
        self.assertTrue(study.score(self.data)['screen'])
        for r in self.data[1::3]:
            r['native']['down_seconds'][1][0][7] = .0104
        self.assertEqual(study.score(self.data)['reasons'], ['E_warm_t8'])
        for r in self.data[2::3]:
            r['native']['pool_seconds'] = .0013
        self.assertIn('gain-not-above-drift', study.score(self.data)['reasons'])

    def test_faster_control_nonfinite_reordered_and_truncated(self):
        for r in self.data[2::3]:
            r['native']['pool_seconds'] = .00091
        self.assertIn('time-gain-below-5pct', study.score(self.data)['reasons'])
        for samples in (self.data[::-1], self.data[1:]):
            with self.assertRaises(Invalid):
                study.score(samples)
        self.data[-1]['native']['pool_seconds'] = float('nan')
        with self.assertRaises(Invalid):
            study.score(self.data)
