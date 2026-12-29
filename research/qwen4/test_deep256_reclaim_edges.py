import unittest

from deep256_panel import Invalid
import deep256_reclaim_edges as edges
import test_deep256_reclaim_baseline as baseline


class KernelEdges(unittest.TestCase):
    def setUp(self):
        fixture = baseline.ReclaimBaseline()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.rows = [dict(phase=name, at=i+1, sample=fixture.at(10 * baseline.SECOND * i))
                     for i, name in enumerate(edges.labels(('S1', 'S2')))]
        self.paging = dict(baseline=dict(pswpin=7, pswpout=9), last=dict(pswpin=7, pswpout=9),
                           swap_in_pages=0, swap_out_pages=0)

    def check(self):
        return edges.check(self.rows, ('S1', 'S2'), baseline.BOOT, self.paging)

    def test_return_and_full_worker_coverage(self):
        self.assertEqual(self.check()['observations'], 9)
        self.rows.pop(4)
        with self.assertRaises(Invalid):
            self.check()

    def test_equal_totals_do_not_substitute_for_observer_endpoints(self):
        self.paging['baseline']['pswpin'] += 1
        self.paging['last']['pswpin'] += 1
        with self.assertRaises(Invalid):
            self.check()

    def test_a_real_paging_delta_can_be_accounted_but_not_ignored(self):
        self.rows[-1]['sample']['vmstat_after']['pswpout'] += 5
        with self.assertRaises(Invalid):
            self.check()
        self.paging['last']['pswpout'] += 5
        self.paging['swap_out_pages'] = 5
        self.assertTrue(self.check()['reconciled'])
