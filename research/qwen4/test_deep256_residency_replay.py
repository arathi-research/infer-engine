from io import BytesIO
import unittest

from deep256_panel import Invalid
import deep256_residency_replay as replay
from test_deep256_route_boundaries import _region


class ResidencyReplay(unittest.TestCase):
    def test_halves_are_distinct_units_and_repeated_rows_are_weighted(self):
        data = _region((12, 3), 2)
        hot = [0xfc] * 40
        part = replay._request(BytesIO(data), hot, 2, (12, 3), 15)
        self.assertEqual(part.counts[39*256+1], [3, 15])
        self.assertEqual(part.flags, 960)
        self.assertEqual(part.active(hot), 120)
        self.assertEqual(part.active([0xfd] * 40), 120)
        self.assertEqual(part.active([0xff] * 39 + [0xfe]), 3)
        self.assertEqual(part.active([0xff] * 40), 0)

    def test_control_residency_mismatch_blocks_even_with_the_same_total(self):
        raw = _region((1,), 2)
        with self.assertRaisesRegex(Invalid, 'native residency'):
            replay._request(BytesIO(raw), [0xfa] + [0xfc] * 39, 1, (1,), 1)
        with self.assertRaisesRegex(Invalid, 'width'):
            replay._request(BytesIO(raw), [0xfc] * 40, 1, (1,), 2)

    def test_check_complete_fields_even_if_final_tool_record_is_partial(self):
        hot = [0xfc] * 40
        data = _region((1,), 2) + b'0 1 8 2 | 0:1:0 1:1:0 2:1:1 3:1:'
        self.assertEqual(replay._tool_flags(BytesIO(data), hot), 323)
        with self.assertRaises(Invalid):
            replay._tool_flags(BytesIO(data+b'0'), hot)

    def test_full_rank_does_not_make_every_pair_resident(self):
        order = list(range(10240))
        masks = replay._masks(order)
        self.assertEqual(sum(m.bit_count() for m in masks), 9400)
        self.assertFalse(masks[9399//256] & (1 << (9400%256)))
        self.assertTrue(masks[9399//256] & (1 << (9399%256)))
