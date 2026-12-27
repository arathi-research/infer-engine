import unittest

from deep256_panel import Invalid
import deep256_single_study as study

LLC = 33 << 20


def samples():
    def bracket(timed):
        return [[12., 10., 9., 10.1, 12.1] for _ in range(17)] if timed else []
    return [dict(core=core, kind=kind, checked_rows=196608, synthetic_rows=128, parity=True,
                 nonzero_matrices=96, working_set_bytes=56623104, llc_bytes=LLC,
                 warm=bracket(timed), rotating=bracket(timed))
            for timed in (False, True) for core, kind in [(0, 'P'), (16, 'E')]]


class Single(unittest.TestCase):
    def test_faster_control_and_paired_resampling(self):
        rows = samples()
        scored = study.score(rows, LLC)
        self.assertTrue(scored['passed'])
        self.assertEqual(scored['comparisons']['P_rotating']['generic']['ci95'], [10/9, 10/9])
        for r in rows[2]['rotating']:
            r[3] = 9.2
        self.assertEqual(study.score(rows, LLC)['failures'], ['P_rotating:generic'])

    def test_big_drift_or_noisy_lower_tail_rejects_fast_median(self):
        rows = samples()
        for row in rows[2]['rotating']:
            row[0] = 17
        self.assertEqual(study.score(rows, LLC)['failures'], ['P_rotating:stock'])
        rows = samples()
        for row in rows[2]['rotating'][:8]:
            row[2] = 11
        self.assertEqual(study.score(rows, LLC)['failures'], ['P_rotating:generic'])

    def test_warm_and_efficiency_core_regressions_cannot_hide(self):
        rows = samples()
        for arm, case in ((2, 'warm'), (3, 'warm'), (3, 'rotating')):
            for row in rows[arm][case]:
                row[2] = 10.31
        self.assertEqual(study.score(rows, LLC)['failures'], ['P_warm:generic', 'E_warm:generic', 'E_rotating:generic'])

    def test_partial_or_misplaced_frames_invalid(self):
        for bad in (lambda r: r.pop(), lambda r: r.reverse(), lambda r: r[0].update(parity=1),
                    lambda r: r[1].update(checked_rows=196607), lambda r: r[2].update(kind='E'),
                    lambda r: r[2]['rotating'].pop(), lambda r: r[3]['warm'][0].pop(),
                    lambda r: r[3]['warm'][1].__setitem__(0, float('nan')),
                    lambda r: r[3]['warm'][1].__setitem__(4, True)):
            rows = samples()
            bad(rows)
            with self.assertRaises(Invalid):
                study.score(rows, LLC)

    def test_reject_evex_and_wrong_dot_variants(self):
        text = ''
        for name, count in [('opt', 0), ('vnni', 8), ('vnni_k512', 16)]:
            text += '0000 <strata::quant::avx2::dot_q4_K_q8_K_'+name+'(int)>:\n'
            text += '  00:\tc4 00 00\tvpmaddubsw ymm0,ymm1,ymm2\n  01:\tc4 00\tvfmadd132ps ymm0,ymm1,ymm2\n'
            text += '  02:\tc4 00\tvpdpwssd ymm0,ymm1,ymm2\n'*count
        self.assertEqual(study.disassembly(text)['generic']['vpdpwssd'], 8)
        for bad in ('62 00\tvpdpwssd', 'c4 00\tvpdpwssds', 'c4 00\tvpdpbusd'):
            with self.assertRaises(Invalid):
                study.disassembly(text.replace('c4 00\tvpdpwssd', bad, 1))
