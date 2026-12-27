import json
import struct
import unittest

import deep256_static_residency as s


class StaticResidencyTests(unittest.TestCase):
    def setUp(self):
        self.order = list(range(s.PAIRS))
        self.training = [{} for _ in range(16)]
        self.training[0] = {9400: (2, 2)}
        self.candidate = s.learn(self.order, self.training)

    def evaluate(self, transfer=None, warm=None, windows=None, candidate=None):
        if transfer is None:
            transfer = [{9400: (1, 1), 9401: (19, 19)} for _ in range(6)]
        if warm is None:
            warm = [{0: (1, 1)}, {1: (1, 1)}]
        if windows is None:
            windows = [(1, 0)] + [(0, 0)] * 15 + [(1, 1)] * 6 + [(0, 0)] * 2
        return s.evaluate(self.order, candidate or self.candidate, self.training,
                          transfer, warm, windows)

    def test_strict_profile_roundtrip_and_corruption(self):
        raw = s.encode_profile(self.candidate)
        self.assertEqual(s.read_profile(raw), self.candidate)
        for malformed in (raw[:-1], raw + b'X', b'BAD!' + raw[4:],
                          raw[:24] + raw[28:32] + raw[28:],
                          raw[:24 + s.PAIRS * 4] + struct.pack('<i', -1) + raw[28 + s.PAIRS * 4:]):
            with self.subTest(length=len(malformed)), self.assertRaises(ValueError):
                s.read_profile(malformed)
        with self.assertRaises(ValueError):
            s.encode_profile([0] * s.PAIRS)

    def test_ranking_ties_cap_and_strict_gain(self):
        train = [{} for _ in range(16)]
        train[0] = {i: (1, 1) for i in range(36 * 256, 9400)}
        train[0].update({9400: (3, 3), 9401: (3, 3), 9402: (3, 3)})
        result = s.learn(self.order, train)
        self.assertEqual(result[9399], 9400)
        self.assertEqual(result[9398], 9401)
        self.assertEqual(result[9402], 9402)
        self.assertTrue(all(result[i] == self.order[i] for i in range(s.PAIRS)
                            if i not in (9399, 9398, 9400, 9401)))
        train[0] = {9400: (2, 2), 9399: (2, 2), 9398: (2, 2)}
        self.assertEqual(s.learn(self.order, train)[9397], 9400)
        # Every resident ties: no strict gain.
        train[0].update({i: (2, 2) for i in range(36 * 256, 9400)})
        self.assertEqual(s.learn(self.order, train), self.order)
        train[0] = {9400: (1, 1)}
        self.assertEqual(s.learn(self.order, train), self.order)

    def test_exact_five_percent_and_leakage(self):
        result = self.evaluate()
        self.assertTrue(result['screen'])
        self.assertEqual(result['changes'], 1)
        self.assertEqual(result['transfer']['control']['distinct_misses'], 120)
        self.assertEqual(result['transfer']['candidate']['distinct_misses'], 114)
        json.dumps(result)
        transfer = [{9400: (1, 1), 9401: (20, 20)} for _ in range(6)]
        self.assertIn('heldout_distinct_gain_below_5_percent', self.evaluate(transfer=transfer)['reasons'])
        with self.assertRaises(ValueError):
            self.evaluate(candidate=self.order)
        # Warm exposure to an otherwise improved entrant fails even without misses.
        warm = [{9400: (1, 1)}, {0: (1, 1)}]
        windows = [(1, 0)] + [(0, 0)] * 15 + [(1, 1)] * 6 + [(1, 0), (0, 0)]
        self.assertIn('warm_residency_changed', self.evaluate(warm=warm, windows=windows)['reasons'])

    def test_transfer_regressions_and_four_writer_boundary(self):
        transfer = [{9400: (1, 1), 9401: (1, 1)} for _ in range(4)] + [{9401: (1, 1)} for _ in range(2)]
        self.assertTrue(self.evaluate(transfer=transfer)['screen'])
        transfer[3] = {9401: (1, 1)}
        self.assertIn('fewer_than_four_transfer_improvements', self.evaluate(transfer=transfer)['reasons'])
        transfer[3] = {9399: (2, 10), 9401: (2, 2)}
        reasons = self.evaluate(transfer=transfer)['reasons']
        self.assertIn('transfer_distinct_regression', reasons)
        self.assertIn('transfer_weighted_regression', reasons)
        windows = [(1, 0)] + [(0, 0)] * 15 + [(1, 2)] * 6 + [(0, 0)] * 2
        self.assertIn('transfer_window_regression', self.evaluate(windows=windows)['reasons'])

    def test_invalid_inputs_and_unchanged(self):
        for bad in ({True: (1, 1)}, {0: (2, 1)}, {0: (0, 0)}, {0: (1, True)}, {-1: (1, 1)}, {1: (1, 7)}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                s.learn(self.order, [bad] + [{} for _ in range(15)])
        with self.assertRaises(ValueError):
            s.learn(self.order, self.training[:-1])
        with self.assertRaises(ValueError):
            self.evaluate(windows=[(0, 0)] * 24)
        with self.assertRaises(ValueError):
            self.evaluate(windows=[(3, 0)] + [(0, 0)] * 15 + [(1, 1)] * 6 + [(0, 0)] * 2)
        empty = [{} for _ in range(16)]
        result = s.evaluate(self.order, self.order, empty, [{} for _ in range(6)],
                            [{}, {}], [(0, 0)] * 24)
        self.assertFalse(result['screen'])
        self.assertIn('no_changes', result['reasons'])


if __name__ == '__main__':
    unittest.main()
