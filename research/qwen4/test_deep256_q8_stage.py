import unittest
from collections import Counter

import deep256_q8_stage as stage
from deep256_panel import Invalid
import deep256_stage_study as study


class Q8Stage(unittest.TestCase):
    def test_small_tails_include_scale_and_alignment_costs(self):
        result = stage.model(32)  # 6 records: one partial stock warp; one full + one partial candidate warp.
        self.assertEqual(result['phases'], [0, 4, 8, 12, 16, 20, 24, 28])
        self.assertEqual(result['stock']['global_sectors'], [54]*8)
        self.assertEqual(result['candidate']['global_sectors'], [14, 14, 14, 14, 14, 15, 15, 14])
        self.assertEqual(result['stock']['shared_rounds'], {'4': 17, '8': 9, '16': 5})
        self.assertEqual(result['candidate']['shared_rounds'], {'4': 4})
        self.assertEqual(result['proof']['activation_bytes'], 192)
        self.assertEqual(result['proof']['scale_bytes'], 24)

    def test_cta_loop_wrap_and_partial_final_warp(self):
        result = stage.model(1376)  # 258 records: eight full stock warps, then two records in the next iteration.
        stock, candidate = result['stock'], result['candidate']
        self.assertEqual(stock['shared_quant_rounds_per_issue'], 65)
        self.assertEqual(stock['shared_scale_rounds'], 9)
        self.assertEqual(stock['shared_rounds'], {'4': 529, '8': 269, '16': 139})
        self.assertEqual(candidate['shared_rounds'], {'4': 130})
        self.assertEqual(stock['global_sectors'], [2322]*8)
        # Per issue, the cooperative quant spans touch every intervening sector
        # (each internal gap is four bytes), plus one scale sector per record.
        expected = [258 + sum((36*min(b + 4, 258) - 1 + phase)//32 -
                              (36*b + 4 + phase)//32 + 1 for b in range(0, 258, 4))
                    for phase in range(0, 32, 4)]
        self.assertEqual(candidate['global_sectors'], expected)
        self.assertEqual(result['proof']['finite_scale_cases'], 12)

    def test_strict_gains_across_lanes_per_row_and_vector_assumptions(self):
        for k in (128, 992, 1024, 2016, 2048):
            with self.subTest(k=k):
                result = stage.model(k)
                stock, candidate = result['stock'], result['candidate']
                for a, b in zip(candidate['global_sectors'], stock['global_sectors'], strict=True):
                    self.assertLess(a, b)
                self.assertLess(candidate['shared_rounds']['4'], min(stock['shared_rounds'].values()))
                self.assertEqual(result['proof']['activation_bytes'], 6*k)
                self.assertEqual(result['proof']['scale_bytes'], 6*k//8)

    def test_empty_and_misaligned_shapes(self):
        for arm in ('stock', 'candidate'):
            result = stage.model(0)[arm]
            self.assertEqual(result['global_sectors'], [0]*8)
            self.assertEqual(set(result['shared_rounds'].values()), {0})
        for invalid in (-32, 1, 33, 32.0, False):
            with self.subTest(k=invalid), self.assertRaises(ValueError):
                stage.model(invalid)

    def test_bank_service_uses_actual_vector_store_width(self):
        for k in (512, 2048, 4096):
            result = stage.model(k)
            # One warp issues two 128-bit stores per record group, each
            # needing 8 rounds; include the single scale issue as well.
            warps = (6*k//32)//32
            self.assertEqual(result['stock']['shared_rounds']['16'], 17*warps)
            self.assertEqual(result['candidate']['shared_rounds']['4'], 16*warps)

    def test_reject_other_store_widths_and_wrong_xor_tree(self):
        body = Counter({'IDP.4A.S8.S8': 24, 'LDS': 6, 'LDS.128': 6, 'STG.E': 6,
                        'FFMA.FTZ': 6, 'FMUL.FTZ': 6, 'FADD.FTZ': 30, 'SHFL.BFLY': 30})
        scales = Counter({'LDG.E.U16.CONSTANT': 1, 'HADD2.F32': 1})
        load = scales + Counter({'LDG.E.CONSTANT': 8, 'STS.128': 2, 'STS': 1})
        self.assertEqual(study.lowering((load, body), False, 32)['xor_shuffles'], 30)
        cooperative = scales + Counter({'LDG.E': 1, 'STS': 2})
        self.assertEqual(study.lowering((cooperative, body), True, 32)['signed_dp4a'], 24)
        with self.assertRaises(Invalid):
            study.lowering((cooperative, body), True, 8)
        with self.assertRaises(Invalid):
            study.lowering((load, body), True, 32)
        load['STS.128'], load['STS.64'] = 0, 4
        with self.assertRaises(Invalid):
            study.lowering((load, body), False, 32)

    def test_register_rounding_and_shared_memory_cliffs(self):
        self.assertEqual(study.resources(48, 3456), 5)
        self.assertEqual(study.resources(49, 3456), 4)
        self.assertEqual(study.resources(48, 27648), 3)


if __name__ == '__main__':
    unittest.main()
