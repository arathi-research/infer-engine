import unittest

import deep256_matched_loader as matched
from deep256_panel import Invalid
from test_deep256_arena_native import sample


def stock():
    return dict(exe='/stock', args=['--expert-cache', 'auto', '--vram-reserve-mib', '2048',
                                    '--resident-experts', '--ple-io', 'ram'], extra_env={})


def fixed(candidate):
    lines, rows = sample(candidate)
    lines = [line.replace('9400 slots', '9379 slots').replace('840 of 10240', '861 of 10240')
             .replace('9400 in the GPU cache', '9379 in the GPU cache')
             for line in lines if not line.startswith('strata generate: expert cache auto:')]
    if candidate:
        lines = [line.replace('cudaHostRegister PORTABLE ok; using 4 KB pages',
                              'cudaHostRegister PORTABLE ok; MAP_HUGETLB unavailable; '
                              'transparent huge pages skipped (STRATA_NO_ARENA_THP)')
                 for line in lines]
    return lines, rows


class MatchedLoader(unittest.TestCase):
    def test_pair_is_only_fixed_capacity_backing_and_hint(self):
        cfg = stock()
        control, candidate = matched.pair(cfg)
        self.assertEqual(cfg, stock())
        self.assertEqual(control['args'][1], '9379')
        self.assertEqual(control['args'][3], '2048')
        self.assertEqual(candidate['args'], [x for x in control['args'] if x != '--resident-experts'])
        self.assertEqual(candidate['extra_env'], {'STRATA_NO_ARENA_THP': '1'})
        for changed in (dict(cfg, extra_env={'STRATA_NO_ARENA_THP': '1'}),
                        dict(cfg, args=cfg['args'] + ['--expert-cache', 'auto']),
                        dict(cfg, args=[x if x != '2048' else '1024' for x in cfg['args']]),
                        dict(cfg, args=cfg['args'] + ['--mmap-experts'])):
            with self.assertRaises(Invalid):
                matched.pair(changed)

    def test_real_fixed_banners_and_hint(self):
        for candidate in (False, True):
            lines, rows = fixed(candidate)
            result = matched.native('\n'.join(lines), rows, candidate=candidate)
            self.assertTrue(result['matched'], result['reasons'])
            self.assertEqual(result['expert_slots'], 9379)
            self.assertEqual(result['writer_offered'], 6)
            self.assertEqual(result['thp_skipped'], candidate)

    def test_auto_or_changed_capacity_never_passes(self):
        lines, rows = fixed(False)
        for changed in (lines + ['strata generate: expert cache auto: 1.00 GiB free -> 9379 slots'],
                        [line.replace('9379 slots', '9398 slots') for line in lines],
                        lines + [next(line for line in lines if line.startswith('strata generate: expert cache '))],
                        [line.replace('861 of 10240', '840 of 10240') for line in lines],
                        lines + ['strata generate: trying a smaller expert cache: 3 slots']):
            self.assertFalse(matched.native('\n'.join(changed), rows, candidate=False)['matched'])

    def test_exact_opt_out_and_fallback(self):
        lines, rows = fixed(True)
        for changed in ([line.replace('STRATA_NO_ARENA_THP', 'STRATA_ARENA_THP') for line in lines],
                        lines + [matched._THP],
                        lines + ['transparent huge pages requested (MADV_HUGEPAGE)'],
                        lines + ['strata generate: not enough RAM for the expert arena'],
                        [line.replace('cudaHostRegister PORTABLE ok', 'cudaHostRegister failed') for line in lines]):
            self.assertFalse(matched.native('\n'.join(changed), rows, candidate=True)['matched'])

    def test_request_disagreement_is_invalid_not_a_mismatch(self):
        lines, rows = fixed(True)
        rows[1]['native']['predicted_n'] += 1
        with self.assertRaises(Invalid):
            matched.native('\n'.join(lines), rows, candidate=True)

    def test_conservative_memory_uses_worker_peak_swap_and_all_arms(self):
        gib = 1 << 30
        row = dict(resources=dict(available_bytes=50*gib, peak_bytes=10*gib, gpu_free_mib=2000),
                   worker=[{'cg': {'memory.current': 11*gib, 'memory.swap.current': 0}}])
        audits = {k: row for k in ('A1', 'B1', 'B2', 'A2')}
        result = matched._memory(audits)
        self.assertTrue(all(x['screen'] for x in result.values()))
        self.assertEqual(result['A1']['extra_retained_bytes'], (10240 + 19) * matched._BLOB)
        self.assertEqual(result['B1']['worker_upper_bytes'], 13 * gib)
        high = dict(row, worker=[{'cg': {'memory.current': 51*gib + 1, 'memory.swap.current': 0}}])
        self.assertFalse(matched._memory(dict(audits, B1=high))['B1']['screen'])
        bad = dict(row, worker=[{'cg': {'memory.current': 11*gib, 'memory.swap.current': 1}}])
        self.assertFalse(matched._memory(dict(audits, B2=bad))['B2']['screen'])


if __name__ == '__main__':
    unittest.main()
