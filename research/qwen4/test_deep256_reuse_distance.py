import unittest

from deep256_panel import Invalid
import deep256_reuse_distance as reuse


def _job(expert, rows=1, *, layer=0, hit=False):
    return layer, ((expert, rows, hit),) + tuple((e, rows, True) for e in range(249, 256))


def _panel(original, transfer, next_writer=()):
    return reuse._evaluate(iter([original] + [()] * 15 + [transfer, next_writer] + [()] * 4))


class ExpansionDistance(unittest.TestCase):
    def test_multirow_jobs_layer_identity_and_writer_boundaries(self):
        first = (_job(0, 6), _job(0, 2, layer=1), _job(0, 4))
        second = (_job(0, 3, layer=1), _job(0, 5, layer=1))
        result = _panel(first, second, (_job(0, 6, layer=1),))
        original = result['original']
        self.assertEqual((original['cpu_jobs'], original['cpu_rows']), (3, 12))
        self.assertEqual(original['no_cache_expansion_bytes'], 18 << 20)
        self.assertEqual((original['first_touch_jobs'], original['first_touch_rows'],
                          original['first_touch_bytes']), (2, 8, 12 << 20))
        primary = original['by_mib']['256']
        self.assertEqual((primary['fill_bytes'], primary['avoided_expansion_bytes']), (12 << 20, 6 << 20))
        transfer = result['transfer']
        self.assertEqual((transfer['first_touch_bytes'], transfer['reuse_distance_p50'],
                          transfer['reuse_distance_p95']), (0, 0, 1))
        primary = transfer['by_mib']['256']
        self.assertEqual((primary['across_writer_jobs'], primary['across_writer_rows']), (2, 9))
        self.assertEqual((primary['within_writer_jobs'], primary['within_writer_rows']), (1, 5))
        self.assertEqual((primary['fills'], primary['covered_rows']), (0, 14))

    def test_whole_triples_and_evicted_repeats_are_not_cold(self):
        for name, slots in (('64', 10), ('256', 42), ('1024', 170)):
            with self.subTest(name=name):
                sweep = tuple(_job(e) for e in range(slots + 1))
                # Neither admitting nor refreshing on stock GPU hits is allowed.
                first = (_job(0, hit=True),) + sweep[:-1] + (_job(0, hit=True), sweep[-1])
                report = _panel(first, (_job(0, 5),))
                self.assertEqual(report['original']['first_touch_jobs'], slots + 1)
                transfer = report['transfer']
                self.assertEqual((transfer['reuse_distance_p50'], transfer['first_touch_jobs']), (slots, 0))
                arm = transfer['by_mib'][name]
                self.assertEqual((arm['fills'], arm['covered_rows']), (1, 0))
                bound = transfer['by_mib']['unbounded']
                self.assertEqual((bound['fills'], bound['across_writer_rows']), (0, 5))

    def test_distance_counts_distinct_jobs_and_respects_intragroup_order(self):
        prefix = tuple(_job(e) for e in range(10)) + (_job(9),) * 4
        stock = tuple((e, 1, True) for e in range(250, 256))
        for a, b, covered in ((0, 10, 5), (10, 0, 4)):
            dispatch = (0, ((a, 1, False), (b, 1, False)) + stock)
            group = _panel(prefix + (dispatch,), ())['original']
            self.assertEqual(group['by_mib']['64']['covered_jobs'], covered)
            self.assertEqual(group['reuse_distance_p95'], 9 if a == 0 else 10)

    def test_primary_requires_both_weight_and_bytes_in_each_stratum(self):
        original = (_job(0, 3), _job(0))
        transfer = (_job(1, 3), _job(1))
        self.assertTrue(_panel(original, transfer)['screen'])
        self.assertFalse(_panel(original, (_job(1, 4), _job(1)))['screen'])
        self.assertFalse(_panel((_job(0), _job(2), _job(0, 6)), transfer)['screen'])
        self.assertFalse(_panel(original, (_job(1, hit=True),))['screen'])
        for length in (21, 23):
            with self.assertRaises(Invalid):
                reuse._evaluate([original] * length)
