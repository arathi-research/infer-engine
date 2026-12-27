from io import BytesIO
import json
import unittest

import deep256_campaign_arithmetic as a
from deep256_panel import Invalid
from test_deep256_campaign_down import layout_fixture
from test_deep256_route_boundaries import _region


def cells():
    rows = []
    for i in range(8):
        for width in a.WIDTHS:
            row = dict(expert=i, width=width)
            for name, channels in a.STAGES.items():
                row[name] = dict(n=width * channels, mismatch=0, bit_mismatch=0, l1_num=0,
                                 l1_den=width, max_abs=0, cpu_repeat=0, gpu_repeat=0)
            rows.append(row)
    return rows


def frame(rows):
    return b''.join(json.dumps(row).encode('ascii') + b'\n' for row in rows)


class Arithmetic(unittest.TestCase):
    def test_select_last_miss_only_when_the_integer_policy_would_round_to_zero(self):
        short = _region((12,), 7) + _region((12,), 3) + _region((3,), 2)
        stream = BytesIO(short + _region((1,), 4))
        selected = a.routes.first_extras(stream)
        self.assertEqual(selected, [(i, 2) for i in range(0, 40, 5)])
        self.assertEqual(stream.tell(), len(short))
        for count in (0, 1, 7):
            with self.assertRaises(Invalid):
                a.routes.first_extras(BytesIO(_region((12, 12, 3), count)))
        with self.assertRaises(Invalid):
            a.routes.first_extras(BytesIO(short[:-30]))

    def test_offsets_use_separate_tensor_strides_and_correct_layer(self):
        lines, _, _ = layout_fixture()
        selected = [(i, 255) for i in range(0, 40, 5)]
        offsets = a._offsets('\n'.join(lines), selected)
        for band, (layer, expert) in enumerate(selected):
            gate, up, down = map(int, lines[layer+1].split()[-3:])
            self.assertEqual(offsets[3*band:3*band+3], [gate+557056*expert, up+557056*expert, down+589824*expert])
        for bad in ([(0, 2)]*8, [(0, 256), *selected[1:]], selected[:-1]):
            with self.assertRaises(Invalid):
                a._offsets('\n'.join(lines), bad)

    def test_pool_errors_by_component_and_separate_signed_zero(self):
        rows = cells()
        self.assertTrue(a.reduce(frame(rows))['bitwise_equal'])
        rows[0]['down']['bit_mismatch'] = 1
        result = a.reduce(frame(rows))
        self.assertFalse(result['bitwise_equal'])
        self.assertEqual(result['stages']['down']['numeric_differences'], 0)
        rows[-1]['down'].update(bit_mismatch=2, mismatch=2, l1_num=3, max_abs=2)
        result = a.reduce(frame(rows))
        self.assertEqual(result['stages']['down'], dict(components=212992, numeric_differences=2, bit_differences=3,
                         differing_cells=2, relative_l1=3/104, max_abs=2))
        self.assertEqual(result['down_by_width']['6']['relative_l1'], 3/48)
        self.assertFalse(result['passed'])

    def test_reject_bad_norms_unstable_repeats_and_inconsistent_input(self):
        for changes in (dict(gpu_repeat=1), dict(cpu_repeat=1), dict(mismatch=True), dict(l1_den=0),
                        dict(l1_num=float('inf')), dict(max_abs=float('nan')), dict(n=1), dict(mismatch=1),
                        dict(bit_mismatch=1, mismatch=1, max_abs=1, l1_num=2), dict(unknown=3)):
            rows = cells()
            rows[-1]['hidden'].update(**changes)
            with self.subTest(changes=changes), self.assertRaises(Invalid):
                a.reduce(frame(rows))
        rows = cells()
        rows[4]['act']['l1_den'] = 9
        with self.assertRaises(Invalid):
            a.reduce(frame(rows))

    def test_reject_wrong_expert_order_extra_rows_and_duplicate_keys(self):
        rows = cells()
        raw = frame(rows)
        for malformed in (raw[:-1], raw + b'{}\n', frame(rows[1:]+rows[:1]), frame(rows[:-1]+rows[:1]),
                          raw.replace(b'"n":', b'"n": 0, "n":', 1), b'x' * 65536 + raw):
            with self.assertRaises(Invalid):
                a.reduce(malformed)
