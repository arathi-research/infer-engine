from copy import deepcopy
import unittest

from deep256_panel import Invalid
import deep256_reclaim_phases as study
import test_deep256_reclaim_baseline as baseline


class KernelPartition(unittest.TestCase):
    def setUp(self):
        fixture = baseline.ReclaimBaseline()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.samples = [fixture.at(i*4*baseline.SECOND) for i in range(6)]
        for i, row in enumerate(self.samples):
            if i >= 2:
                for name in ('vmstat', 'vmstat_after'):
                    row[name]['pgscan_direct'] += 10
                    row[name]['pswpout'] += 4
                    row[name]['thp_fault_alloc'] += 5
            if i >= 3:
                row['psi_total_us']['full'] += 123
                row['vmstat_after']['pgscan_direct'] += 3
                if i > 3:
                    row['vmstat']['pgscan_direct'] += 3
        self.timeline = dict(global_pages=dict(unknown_intervals=0, observed_pswpin_pages=0, observed_pswpout_pages=4),
                             gaps=[dict(phase=phase, pswpin_pages=0, pswpout_pages=4 if phase=='startup' else 0)
                                   for phase in ('drain', 'startup', 'graded', 'release', 'restore')])

    def spans(self):
        return study._spans(self.samples, ['B1'], self.timeline)

    def test_scans_and_gaps_are_disjoint(self):
        result = self.spans()
        self.assertTrue(result['screen'])
        self.assertEqual(result['vmstat_delta']['pgscan_direct'], 13)
        self.assertEqual(result['scan_deltas']['pgscan_direct'], 3)
        startup = result['phases'][1]
        self.assertEqual(startup['counters']['pgscan_direct'], 10)
        self.assertEqual(startup['counters']['pswpout'], 4)
        self.assertEqual(startup['counters']['thp_fault_alloc'], 5)
        self.assertEqual(result['phases'][2]['psi_us']['full'], 123)

    def test_root_agreement_does_not_authorize_shifted_phases(self):
        self.timeline['gaps'][1]['pswpout_pages'] = 0
        self.timeline['gaps'][2]['pswpout_pages'] = 4
        result = self.spans()
        self.assertFalse(result['screen'])
        self.assertFalse(result['phases'][1]['paging_aligned'])
        self.assertFalse(result['phases'][2]['paging_aligned'])

    def test_omitted_phase_reset_and_unknown_scope_fail(self):
        for fault in ('missing', 'reset', 'global'):
            with self.subTest(fault=fault):
                rows, proof = deepcopy(self.samples), deepcopy(self.timeline)
                if fault == 'missing':
                    proof['gaps'].pop(1)
                if fault == 'reset':
                    rows[3]['vmstat']['pgsteal_direct'] = 0
                if fault == 'global':
                    proof['global_pages']['unknown_intervals'] = 1
                with self.assertRaises(Invalid):
                    study._spans(rows, ['B1'], proof)
