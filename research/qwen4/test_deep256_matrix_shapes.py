from io import BytesIO
import unittest

from deep256_panel import Invalid
import deep256_matrix_shapes as shapes
from test_deep256_route_boundaries import _region, _receipt


class Shapes(unittest.TestCase):
    def test_split_group_and_multiple_active_widths_retain_order(self):
        groups = shapes.Groups()
        groups.writer(BytesIO(_region((1, 12, 4), 1)), _receipt((1, 12, 4)))
        s = groups.summary()
        self.assertEqual((s['groups'], s['cpu_active'], s['rows']), (160, 160, 17*320))
        self.assertEqual(s['cpu_jobs'], {1: 40, 6: 80, 4: 40})
        self.assertEqual(s['gpu_four_row_tiles'], {1: 280, 4: 840, 2: 560})
        self.assertEqual(groups.cpu[39:41], [bytes([1]), bytes([6])])
        self.assertEqual(groups.gpu[119:121], [bytes([6]*7), bytes([4]*7)])

    def test_no_cpu_group_is_not_a_zero_width_job(self):
        groups = shapes.Groups()
        groups.writer(BytesIO(_region((1, 4), 0)), _receipt((1, 4)))
        self.assertEqual(groups.cpu, [])
        self.assertEqual(len(groups.gpu), 80)
        groups.writer(BytesIO(_region((1, 4), 2)), _receipt((1, 4)))
        summary = groups.summary()
        self.assertEqual(summary['gpu_excluded'], 40)
        self.assertEqual(summary['gpu_jobs'][4], 560)
        self.assertEqual(summary['cpu_rows'], 400)
        self.assertEqual(groups.cpu[-1], bytes([4, 4]))

    def test_schedulable_caps_are_not_inferred_from_expert_count(self):
        groups = shapes.Groups()
        for i, (n, hit) in enumerate(((1, 0), (2, 1), (2, 0), (1, 1), (2, 1), (2, 1), (2, 1), (2, 1), (2, 1))):
            groups.record(0, i, n, hit, i == 0)
        groups.finish()
        self.assertEqual(groups.cpu, [bytes([1, 2])])
        self.assertEqual(groups.gpu, [bytes([2, 1, 2, 2, 2, 2, 2])])
        self.assertEqual(groups.summary()['caps'], {16: 1})
        with self.assertRaises(Invalid):
            groups.record(0, 0, 1, 2, True)

    def test_two_strata_and_empty_sample_rejection(self):
        a, b = shapes.Groups(), shapes.Groups()
        a.cpu = [bytes([1, 2])]*256
        with self.assertRaises(Invalid):
            shapes._sample((a, b), 'cpu')
        b.cpu = [bytes([3, 1])]*256
        raw, sample = shapes._sample((a, b), 'cpu')
        self.assertEqual(raw, b'MIX1 128\n'+b'2 1 2\n'*64+b'2 3 1\n'*64)
        self.assertEqual(sample['widths'], {1: 128, 2: 64, 3: 64})
