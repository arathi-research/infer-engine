import unittest

import deep256_signed_vnni as study
from deep256_panel import Invalid


ASM = '''0000000000000000 <signed_vnni_group>:
   0: c4 e2 75 52 c2        vpdpwssd ymm0,ymm1,ymm2
0000000000000010 <other>:
'''


def sample():
    return dict(seed=173, legal_blocks=768, extreme_blocks=256,
                legal_groups=6088, extreme_groups=2048,
                pair_bound=32512, lane_bound=16646144,
                stock_legal_mismatches=0, stock_extreme_mismatches=0,
                candidate_legal_mismatches=0, candidate_extreme_mismatches=0,
                unexplained_stock_mismatches=0, stock_reduction_mismatches=0,
                candidate_reduction_mismatches=0, guard_failures=0,
                avx2=True, vnni=True)


class SignedVnniTests(unittest.TestCase):
    def test_instruction_spellings_and_prefixes(self):
        self.assertTrue(study.assess(sample(), ASM)['screen'])
        annotated = ASM.replace('vpdpwssd', '{vex} vpdpwssd')
        self.assertTrue(study.assess(sample(), annotated)['screen'])
        self.assertTrue(study.assess(sample(), ASM.replace('c4 e2', 'c5 e2'))['screen'])
        evex = annotated.replace('c4 e2 75 52 c2', '62 e2 75 28 52 c2')
        self.assertFalse(study.assess(sample(), evex)['screen'])
        self.assertFalse(study.assess(sample(), ASM.replace('signed_vnni_group', 'other_group'))['screen'])

    def test_each_detected_mismatch_blocks(self):
        for field in ('stock_legal_mismatches', 'stock_extreme_mismatches',
                      'candidate_legal_mismatches', 'candidate_extreme_mismatches',
                      'unexplained_stock_mismatches', 'stock_reduction_mismatches',
                      'candidate_reduction_mismatches', 'guard_failures'):
            with self.subTest(field=field):
                row = sample()
                row[field] = 1
                self.assertFalse(study.assess(row, ASM)['screen'])

    def test_scalar_unavailable_paths_are_null(self):
        row = sample()
        row.update(avx2=False, vnni=False)
        for key in ('stock_legal_mismatches', 'stock_extreme_mismatches',
                    'candidate_legal_mismatches', 'candidate_extreme_mismatches',
                    'unexplained_stock_mismatches', 'stock_reduction_mismatches',
                    'candidate_reduction_mismatches'):
            row[key] = None
        self.assertFalse(study.assess(row, ASM)['screen'])
        row['candidate_legal_mismatches'] = 0
        with self.assertRaises(Invalid):
            study.assess(row, ASM)

    def test_avx2_without_vnni(self):
        row = sample()
        row['vnni'] = False
        for key in ('candidate_legal_mismatches', 'candidate_extreme_mismatches',
                    'candidate_reduction_mismatches'):
            row[key] = None
        self.assertFalse(study.assess(row, ASM)['screen'])
        row['stock_legal_mismatches'] = None
        with self.assertRaises(Invalid):
            study.assess(row, ASM)

    def test_coverage_and_invalid_flags_rejected(self):
        row = sample()
        row['legal_groups'] = 6087
        with self.assertRaises(Invalid):
            study.assess(row, ASM)
        row = sample()
        row['avx2'] = False
        with self.assertRaises(Invalid):
            study.assess(row, ASM)
        row = sample()
        del row['guard_failures']
        with self.assertRaises(Invalid):
            study.assess(row, ASM)
        row = sample()
        row['candidate_extreme_mismatches'] = True
        with self.assertRaises(Invalid):
            study.assess(row, ASM)


if __name__ == '__main__':
    unittest.main()
