from collections import Counter
from copy import deepcopy
import unittest

import deep256_bounds_study as bounds
from deep256_panel import Invalid


SHAPES = [dict(format='Q8_0', k=k) for k in (512, 2048, 4096)]


def arms():
    sections, images = {}, {}
    for arm, regs in [('before', 45), ('rejected', 54), ('candidate', 48)]:
        rows = {}
        images[arm] = dict(image=arm, kernels=rows)
        sections[arm] = {}
        for lanes in (8, 32):
            role = f'tpr{lanes}'
            kernel = '13kernel_bounds' if arm == 'candidate' else '6kernel'
            load = Counter({'LDG.E.U16.CONSTANT': 1, 'HADD2.F32': 1})
            if arm == 'before':
                load.update({'LDG.E.CONSTANT': 8, 'STS.128': 2, 'STS': 1})
            else:
                load.update({'LDG.E': 1, 'STS': 2})
            xor = 18 if lanes == 8 else 30
            body = Counter({'IDP.4A.S8.S8': 24, 'LDS': 6, 'LDS.128': 6, 'STG.E': 6,
                            'FFMA.FTZ': 6, 'FMUL.FTZ': 6, 'FADD.FTZ': xor, 'SHFL.BFLY': xor})
            rows[role] = dict(symbol=f'_ZN6q8sm60{kernel}ILi6ELi{lanes}EEEv', REG=regs,
                              STACK=0, LOCAL=0, SHARED=0, IMMA=0, LDL=0, STL=0,
                              LDG=9 if arm == 'before' else 2, LDS=12, STS=3 if arm == 'before' else 2,
                              signed_dp4a=24, dp4a=24, chains={'4': 6}, sites=load.total() + body.total() + 1)
            sections[arm][role] = (load, body)
    images['after'] = deepcopy(images['before'])
    sections['after'] = deepcopy(sections['before'])
    return images, sections


def ptx(*, override=None, omit=None):
    yield '.target sm_86, texmode_independent\n'
    for columns in range(1, 9):
        for lanes in (8, 16, 32):
            if (columns, lanes) == omit:
                continue
            name = '13kernel_bounds' if columns == 6 else '6kernel'
            yield f'.visible .entry _ZN6q8sm60{name}ILi{columns}ELi{lanes}EEEv(\n'
            yield '  .param .u64 p\n'
            yield ')\n'
            yield '.maxntid 256, 1, 1\n'
            block = 5 if columns == 6 else None
            if override and (columns, lanes) == override[:2]:
                block = override[2]
            if block is not None:
                yield f'.minnctapersm {block}\n'
            yield '{\n}\n'


class BoundsStudy(unittest.TestCase):
    def test_cta_cliffs_and_actual_vector_stock_traffic(self):
        result = bounds.assess(SHAPES, *arms())
        self.assertTrue(result['eligible'])
        small, middle, large = result['models']
        self.assertEqual(small['cta_bound'], dict(before=5, rejected=4, candidate=5))
        self.assertEqual(middle['cta_bound'], small['cta_bound'])
        self.assertEqual(large['cta_bound'], dict(before=3, rejected=3, candidate=3))
        self.assertEqual(small['bank_rounds'], dict(stock=51, cooperative=48))
        # Each four-record group spans all sectors between its first and last quant byte.
        # Scales add one request per record because their addresses differ by at least 36B.
        expected = [96 + sum((36*(b+4)-1+phase)//32 - (36*b+4+phase)//32 + 1 for b in range(0, 96, 4))
                    for phase in range(0, 32, 4)]
        self.assertEqual(small['candidate']['global_sectors'], expected)

    def test_one_register_over_limit_is_not_eligible_even_when_shared_limited(self):
        images, sections = arms()
        images['candidate']['kernels']['tpr32']['REG'] = 49
        result = bounds.assess(SHAPES, images, sections)
        self.assertFalse(result['eligible'])
        self.assertEqual(result['models'][2]['cta_bound']['candidate'], 3)
        self.assertEqual(result['rejections']['tpr32'], ['register limit exceeded', 'lower CTA residency bound at K=2048'])

    def test_target_spill_is_retained_as_negative_evidence_below_register_limit(self):
        images, sections = arms()
        row = images['candidate']['kernels']['tpr8']
        row.update(REG=44, STACK=16, LOCAL=16, LDL=2, STL=1, sites=row['sites'] + 4)
        sections['candidate']['tpr8'][1].update({'LDL': 2, 'STL': 1})
        result = bounds.assess(SHAPES, images, sections)
        self.assertFalse(result['eligible'])
        self.assertFalse(result['timed'])
        self.assertIn('stack or local traffic', result['rejections']['tpr8'])
        self.assertEqual(result['kernels']['candidate']['tpr8']['stack_bytes'], 16)
        self.assertEqual(result['deltas']['tpr8']['rejected']['instructions'], 4)
        self.assertEqual(result['deltas']['tpr8']['rejected']['memory_by_phase']['compute'], {'LDL': 2, 'STL': 1})

    def test_changed_lowering_does_not_inherit_intended_traffic_claim(self):
        images, sections = arms()
        load, _ = sections['candidate']['tpr32']
        load['STS'] -= 1
        load['STS.64'] += 1
        result = bounds.assess(SHAPES, images, sections)
        self.assertFalse(result['eligible'])
        self.assertTrue(result['models'][0]['traffic_lowering_verified'])
        self.assertFalse(result['models'][1]['traffic_lowering_verified'])
        self.assertFalse(result['models'][2]['traffic_lowering_verified'])
        self.assertEqual(result['deltas']['tpr32']['rejected']['memory_by_phase']['staging'], {'STS': -1, 'STS.64': 1})

    def test_unavailable_staging_sections_do_not_hide_local_traffic(self):
        images, sections = arms()
        images['candidate']['kernels']['tpr8'].update(STACK=32, LDL=2)
        sections['candidate'] = {}
        result = bounds.assess(SHAPES, images, sections)
        self.assertFalse(result['eligible'])
        self.assertIn('missing or ambiguous staging barrier', result['rejections']['tpr8'])
        self.assertEqual(result['kernels']['candidate']['tpr8']['memory_sites']['LDL'], 2)
        self.assertFalse(result['models'][0]['traffic_lowering_verified'])

    def test_reject_changed_stock_or_unregistered_shape(self):
        images, sections = arms()
        images['after']['kernels']['tpr8']['sites'] += 1
        with self.assertRaisesRegex(Invalid, 'changed stock'):
            bounds.assess(SHAPES, images, sections)
        with self.assertRaisesRegex(Invalid, 'packed T6 widths'):
            bounds.assess(SHAPES[:2], *arms())

    def test_launch_directives_are_limited_to_t6_including_unmeasured_tpr16(self):
        self.assertEqual(bounds.launch_metadata(ptx()), dict(bounded=3, stock=21))
        for kwargs in (dict(override=(6, 32, None)), dict(override=(7, 8, 5)), dict(omit=(6, 16))):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(Invalid, 'T6-only launch bounds'):
                bounds.launch_metadata(ptx(**kwargs))


if __name__ == '__main__':
    unittest.main()
