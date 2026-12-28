from copy import deepcopy
import unittest

import deep256_copy_study as copy_study
import deep256_q8_stage as stage
from deep256_panel import Invalid
from test_deep256_bounds_study import SHAPES, arms, ptx


def fixtures():
    images, sections = arms()
    images['staging'] = images.pop('rejected')
    sections['staging'] = sections.pop('rejected')
    images['bounds'] = deepcopy(images['candidate'])
    images['bounds']['image'] = 'bounds'
    sections['bounds'] = deepcopy(sections['candidate'])
    for row in images['candidate']['kernels'].values():
        row['symbol'] = row['symbol'].replace('13kernel_bounds', '6kernel')
    images['after'] = deepcopy(images['before'])
    sections['after'] = deepcopy(sections['before'])
    return images, sections


def launch_ptx():
    for line in ptx():
        line = line.replace('13kernel_bounds', '6kernel')
        if not line.startswith('.minnctapersm'):
            yield line


class CopyStudy(unittest.TestCase):
    def test_overlay_rejects_a_different_cooperative_control(self):
        stock = stage._THREADS_ANCHOR + stage._BEFORE + stage._STOCK + stage._AFTER
        with self.assertRaises(Invalid):
            copy_study.overlay(stock, stock)

    def test_eligible_and_occupancy_models(self):
        result = copy_study.assess(SHAPES, *fixtures())
        self.assertTrue(result['eligible'])
        self.assertEqual([x['cta_bound']['candidate'] for x in result['models']], [5, 5, 3])
        self.assertTrue(all(x['traffic_lowering_verified'] for x in result['models']))
        self.assertIn('bounds', result['deltas']['tpr8'])

    def test_spills_registers_and_changed_compute_are_evidence(self):
        images, sections = fixtures()
        row = images['candidate']['kernels']['tpr32']
        row.update(REG=49, LOCAL=4, LDL=2)
        sections['candidate']['tpr32'][1]['FFMA.FTZ'] += 1
        result = copy_study.assess(SHAPES, images, sections)
        self.assertFalse(result['eligible'])
        reasons = result['rejections']['tpr32']
        self.assertIn('stack or local traffic', reasons)
        self.assertIn('register limit exceeded', reasons)
        self.assertIn('changed compute instruction sites', reasons)
        self.assertIn('lower CTA residency bound at K=2048', reasons)
        self.assertEqual(result['kernels']['candidate']['tpr32']['local_bytes'], 4)

    def test_multiple_copy_bodies_and_missing_barrier_reject(self):
        images, sections = fixtures()
        load = sections['candidate']['tpr8'][0]
        for op in list(load):
            load[op] *= 2
        del sections['candidate']['tpr32']
        result = copy_study.assess(SHAPES, images, sections)
        self.assertFalse(result['eligible'])
        self.assertIn('copy loop has more than one static body', result['rejections']['tpr8'])
        self.assertIn('missing or ambiguous staging barrier', result['rejections']['tpr32'])
        self.assertFalse(result['models'][0]['traffic_lowering_verified'])

    def test_spilling_historical_bounds_without_barrier_is_reported(self):
        images, sections = fixtures()
        sections['bounds'] = {}
        images['bounds']['kernels']['tpr8']['LDL'] = 1
        result = copy_study.assess(SHAPES, images, sections)
        self.assertTrue(result['eligible'])
        self.assertEqual(result['kernels']['bounds']['tpr8']['memory_sites']['LDL'], 1)

    def test_invalid_controls_fail_closed_and_unchanged_candidate_rejects(self):
        images, sections = fixtures()
        images['after']['image'] = 'different'
        with self.assertRaises(Invalid):
            copy_study.assess(SHAPES, images, sections)
        images, sections = fixtures()
        images['candidate']['image'] = images['staging']['image']
        self.assertFalse(copy_study.assess(SHAPES, images, sections)['eligible'])
        with self.assertRaises(Invalid):
            copy_study.assess(SHAPES[:2], *fixtures())

    def test_all_launch_constraints_and_unmeasured_tpr16(self):
        self.assertEqual(len(copy_study.launch_metadata(launch_ptx())), 24)
        text = ''.join(launch_ptx())
        with self.assertRaises(Invalid):
            copy_study.launch_metadata(iter(text.replace('.maxntid 256, 1, 1', '.maxntid 128, 1, 1', 1).splitlines(True)))
        with self.assertRaises(Invalid):
            copy_study.launch_metadata(iter(text.replace('.maxntid 256, 1, 1', '.maxntid 256, 1, 1\n.minnctapersm 5', 1).splitlines(True)))
        with self.assertRaises(Invalid):
            copy_study.launch_metadata(iter((text + '.visible .entry _ZN6q8sm6013kernel_boundsILi6ELi16EEEv(\n)\n.maxntid 256, 1, 1\n{\n}\n').splitlines(True)))


if __name__ == '__main__':
    unittest.main()
