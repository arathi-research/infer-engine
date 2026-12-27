from hashlib import sha256
import json
from struct import pack
from tempfile import TemporaryFile
import unittest

from deep256_forced_taps import Invalid, compare_taps, read_taps

LAYERS = tuple(range(39))
INPUTS = tuple(range(29))
CELL = 2048 * 4
HEADER = 16 + 4 * len(LAYERS)
ROW = 8 + len(LAYERS) * CELL
ZERO_HASH = sha256(bytes(CELL)).hexdigest()
ARMS = ('A1', 'B1', 'B2', 'A2')


def put(stream, offset, data):
    stream.seek(offset)
    stream.write(data)


class ReadTaps(unittest.TestCase):
    def capture(self, *, layers=LAYERS, startup=0, extra=0):
        stream = self.enterContext(TemporaryFile())
        stream.write(pack('<4siii39i', b'STAP', 1, 2048, 39, *layers))
        start = HEADER + startup * ROW
        stream.truncate(start + (29 + extra) * ROW)
        for p in range(29 + extra):
            put(stream, start + p * ROW, pack('<ii', p, INPUTS[p] if p < 29 else 248319))
        return stream, start

    def test_hash_exact_fp32_bytes_by_named_layer_and_exclude_startup(self):
        stream, start = self.capture(layers=LAYERS[::-1], startup=2)
        put(stream, HEADER, pack('<iif', -1, -1, float('inf')))  # irrelevant startup record
        negative_zero = pack('<f', -0.0)
        put(stream, start + 27 * ROW + 8, negative_zero)  # layer 38 in this file
        taps = read_taps(stream, offset=start, inputs=INPUTS, extra=0)
        self.assertEqual(taps, json.loads(json.dumps(taps)))
        expected = [[ZERO_HASH] * 39 for _ in INPUTS]
        expected[27][38] = sha256(negative_zero + bytes(CELL - 4)).hexdigest()
        self.assertEqual(taps, {'sha256': expected})

    def test_zero_and_header_only_offsets_ignore_speculative_payload(self):
        stream, start = self.capture(extra=3)
        baseline = read_taps(stream, offset=0, inputs=INPUTS, extra=3)
        put(stream, start + 31 * ROW + 4, pack('<if', 100, float('nan')))
        self.assertEqual(read_taps(stream, offset=HEADER, inputs=INPUTS, extra=3), baseline)
        no_trailing, _ = self.capture()
        self.assertEqual(read_taps(no_trailing, offset=0, inputs=INPUTS, extra=0), baseline)

    def test_extents_and_ready_boundary(self):
        stream, start = self.capture(startup=1, extra=1)
        for offset, extra in ((0, 1), (start - 1, 1), (start, 0), (start, 2),
                              (start, -1), (start, 4), (True, 1), (start, True)):
            with self.subTest(offset=offset, extra=extra), self.assertRaises(Invalid):
                read_taps(stream, offset=offset, inputs=INPUTS, extra=extra)
        end = start + 30 * ROW
        for length in (end - 1, end + 1):
            with self.subTest(length=length), self.assertRaisesRegex(Invalid, 'length'):
                stream.truncate(length)
                read_taps(stream, offset=start, inputs=INPUTS, extra=1)

    def test_reject_wrong_header_layout_and_numbers(self):
        stream, start = self.capture(startup=1)
        for field, data in ((0, b'PATS'), (4, pack('<i', 2)), (8, pack('>i', 2048)),
                            (12, pack('<i', 38)), (16, pack('<i', 1)), (16, pack('<i', 39))):
            with self.subTest(field=field, data=data), self.assertRaisesRegex(Invalid, 'tap header'):
                put(stream, 0, pack('<4siii39i', b'STAP', 1, 2048, 39, *LAYERS))
                put(stream, field, data)
                read_taps(stream, offset=start, inputs=INPUTS, extra=0)

    def test_reject_misbound_rows_and_nonfinite_valid_cells(self):
        stream, start = self.capture(extra=1)
        for p, at, token in ((27, 26, 27), (28, 28, 27), (29, 30, 0), (29, 29, -1), (29, 29, 248320)):
            with self.subTest(p=p, at=at, token=token), self.assertRaisesRegex(Invalid, 'tap (row|input)'):
                put(stream, start + p * ROW, pack('<ii', at, token))
                try:
                    read_taps(stream, offset=0, inputs=INPUTS, extra=1)
                finally:
                    put(stream, start + p * ROW, pack('<ii', p, INPUTS[p] if p < 29 else 248319))
        for nonfinite in (float('nan'), float('-inf')):
            with self.subTest(nonfinite=nonfinite), self.assertRaisesRegex(Invalid, 'nonfinite'):
                put(stream, start + 29 * ROW - 4, pack('<f', nonfinite))
                read_taps(stream, offset=0, inputs=INPUTS, extra=1)
        for bad in (INPUTS[:-1], (*INPUTS[:-1], True), (*INPUTS[:-1], 248320)):
            with self.assertRaisesRegex(Invalid, 'expected tap inputs'):
                read_taps(stream, offset=0, inputs=bad, extra=1)


class CompareTaps(unittest.TestCase):
    def setUp(self):
        self.arms = {arm: {'sha256': [[ZERO_HASH] * 39 for _ in INPUTS]} for arm in ARMS}

    def change(self, arm, position, layer):
        self.arms[arm]['sha256'][position][layer] = sha256(b'alt').hexdigest()

    def test_identical_and_stable_difference_have_no_drift(self):
        same = compare_taps(self.arms)
        self.assertEqual((same['status'], same['distinct_cells']), ('identical', 0))
        self.assertEqual(same['first_repeatable'], dict(by_position=None, by_layer=None))
        for arm in ('B1', 'B2'):
            self.change(arm, 0, 38)
            self.change(arm, 27, 0)
        result = compare_taps(json.loads(json.dumps(self.arms)))
        self.assertEqual(result['status'], 'stable_difference')
        self.assertEqual(result['cells'], 1131)
        self.assertEqual(result['repeatable_changed_cells'], result['distinct_cells'])
        self.assertEqual(result['unstable_cells'], 0)
        self.assertEqual(result['first_repeatable'], dict(by_position=[0, 38], by_layer=[27, 0]))
        self.assertNotIn(ZERO_HASH, json.dumps(result))

    def test_repeat_drift_blocks_only_later_frontiers_in_each_order(self):
        for arm in ('B1', 'B2'):
            self.change(arm, 4, 8)
        self.change('A2', 8, 1)
        self.change('B2', 9, 8)
        result = compare_taps(self.arms)
        self.assertEqual(result['status'], 'unstable')
        self.assertEqual((result['distinct_cells'], result['unstable_cells'],
                          result['repeatable_changed_cells']), (3, 2, 1))
        self.assertEqual(result['first_repeatable'], dict(by_position=[4, 8], by_layer=None))
        self.assertEqual(result['first_unstable'], dict(by_position=[8, 1], by_layer=[8, 1]))
        want = {'A1-A2': (1, [8, 1], [8, 1]), 'B1-B2': (1, [9, 8], [9, 8]),
                'A1-B1': (1, [4, 8], [4, 8]), 'A1-B2': (2, [4, 8], [4, 8]),
                'A2-B1': (2, [4, 8], [8, 1]), 'A2-B2': (3, [4, 8], [8, 1])}
        self.assertEqual(result['contrasts'], {k: dict(changed_cells=n, by_position=p, by_layer=l)
                                               for k, (n, p, l) in want.items()})

    def test_drift_at_first_cross_difference_is_not_repeatable(self):
        self.change('B1', 0, 0)
        self.change('B2', 1, 1)
        self.change('B1', 2, 2)
        self.change('B2', 2, 2)
        result = compare_taps(self.arms)
        self.assertEqual(result['first_repeatable'], dict(by_position=None, by_layer=None))
        self.assertEqual(result['status'], 'unstable')

    def test_reject_missing_arms_and_malformed_receipts(self):
        good = self.arms.pop('A2')
        with self.assertRaisesRegex(Invalid, 'arms'):
            compare_taps(self.arms)
        for bad in ({}, {'sha256': good['sha256'][:-1]}, {'sha256': [row[:-1] for row in good['sha256']]},
                    {'sha256': [[ZERO_HASH] * 38 + ['0' * 63 + 'z'] for _ in INPUTS]}):
            with self.subTest(bad_type=list(bad)), self.assertRaisesRegex(Invalid, 'receipt'):
                compare_taps(dict(self.arms, A2=bad))
