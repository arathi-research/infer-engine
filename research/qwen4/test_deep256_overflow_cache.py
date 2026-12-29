from collections import OrderedDict
import unittest

import deep256_overflow_cache as overflow
from deep256_panel import Invalid


def _job(expert, rows=1, *, layer=0, hit=False):
    stock = tuple((e, rows, True) for e in range(249, 256))
    return layer, ((expert, rows, hit),) + stock


def _panel(original, transfer):
    stock = [(_job(99, hit=True),)]
    return overflow._evaluate([original] + stock * 15 + [transfer] + stock * 5)


class OverflowCache(unittest.TestCase):
    def test_batch_looks_up_before_eviction_then_fills_in_job_order(self):
        a, b, c = (((0, e), 1) for e in range(3))
        for lru in (True, False):
            jobs = ((a,), (b, a), (b,))
            self.assertEqual(overflow._replay(jobs, OrderedDict(), 1, lru), (2, 2, 2, 1))
        jobs = ((a, b), (a,), (c,), (a,))
        self.assertEqual(overflow._replay(jobs, OrderedDict(), 2, True), (2, 2, 3, 1))
        self.assertEqual(overflow._replay(jobs, OrderedDict(), 2, False), (1, 1, 4, 2))

    def test_cold_start_layer_keys_and_warm_transfer(self):
        first = (_job(3, hit=True), _job(3), _job(3, 4, layer=1))
        writers = [first] + [(_job(3, 2, layer=1),)] * 15 + [(_job(3), _job(3, 2, layer=1))] * 6
        report = overflow._evaluate(iter(writers))
        group = report['original']
        self.assertEqual((group['baseline_jobs'], group['baseline_rows']), (17, 35))
        original = group['by_mib']['128']['lru']
        self.assertEqual((original['saved_jobs'], original['saved_rows'], original['loads']), (15, 30, 2))
        self.assertEqual(original['hit_rate'], 15 / 17)
        self.assertEqual(original['worst_writer_saved_rows'], 0)
        transfer = report['transfer']['by_mib']['128']['lru']
        self.assertEqual((transfer['saved_jobs'], transfer['saved_rows'], transfer['loads']), (12, 18, 0))
        self.assertEqual((transfer['worst_writer_saved_jobs'], transfer['worst_writer_saved_rows']), (2, 3))
        self.assertTrue(report['screen'])
        with self.assertRaises(Invalid):
            overflow._evaluate(writers[:-1])
        with self.assertRaises(Invalid):
            overflow._evaluate(writers + [first])

    def test_only_whole_payloads_fit_and_stock_hits_do_not_refresh(self):
        sweep = tuple(_job(e) for e in range(79))
        writer = sweep[:-1] + (_job(0, hit=True), sweep[-1]) + sweep
        sizes = _panel(writer, sweep)['original']['by_mib']
        for mib, slots, hits, loads, evictions in ((0, 0, 0, 0, 0), (64, 39, 0, 158, 119),
                                                   (128, 78, 0, 158, 80), (256, 157, 79, 79, 0)):
            arm = sizes[str(mib)]
            self.assertEqual(arm['slots'], slots)
            for policy in ('lru', 'fifo'):
                sample = arm[policy]
                self.assertEqual((sample['saved_jobs'], sample['loads'], sample['evictions']),
                                 (hits, loads, evictions))
                self.assertEqual(sample['filled_bytes'], loads * 1_703_936)

    def test_weighted_threshold_and_copy_limit_apply_in_each_stratum(self):
        original = (_job(0, 4), _job(0))
        transfer = (_job(1, 4), _job(1))
        self.assertTrue(_panel(original, transfer)['screen'])
        report = _panel(original, (_job(1, 5), _job(1)))
        primary = report['transfer']['by_mib']['128']['lru']
        self.assertEqual(primary['hit_rate'], 0.5)
        self.assertEqual(primary['saved_row_fraction'], 1 / 6)
        self.assertFalse(report['screen'])
        self.assertFalse(_panel((_job(0), _job(2), _job(0)), transfer)['screen'])

    def test_fifo_advantage_blocks_even_when_weighted_and_copy_gates_pass(self):
        fill = tuple(_job(e) for e in range(78))
        writer = fill + (_job(0),) * 80 + (_job(78), _job(1))
        report = _panel(writer, (_job(200), _job(200)))
        primary = report['original']['by_mib']['128']
        self.assertEqual((primary['lru']['saved_jobs'], primary['fifo']['saved_jobs']), (80, 81))
        self.assertFalse(report['screen'])
