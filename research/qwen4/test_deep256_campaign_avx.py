import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import deep256_campaign_avx as avx


class DecisionTests(unittest.TestCase):
    def bracket(self, before=1.0, trial=0.9, after=1.0):
        return [[[before] * 10, [trial] * 10, [after] * 10] for _ in range(17)]

    def test_paired_gain_and_secondary_regression(self):
        rows = self.bracket()
        self.assertTrue(avx.decide(rows)['passed'])
        for triple in rows:
            triple[1][8] = 1.04
        self.assertFalse(avx.decide(rows)['passed'])

    def test_flat_drift_and_missing_or_bad_samples(self):
        self.assertFalse(avx.decide(self.bracket(trial=1.0))['passed'])
        self.assertFalse(avx.decide(self.bracket(before=1.0, trial=.94, after=1.2))['passed'])
        with self.assertRaises(ValueError):
            avx.decide(self.bracket()[:-1])
        rows = self.bracket()
        rows[0][1][2] = math.nan
        with self.assertRaises(ValueError):
            avx.decide(rows)
        rows[0][1][2] = 0
        with self.assertRaises(ValueError):
            avx.decide(rows)

    def test_layout_checks_all_rows_and_ranges(self):
        header = '# strata native experts v3: (n_expert 256, total 1)\n'
        row = '0 23 12 0 1703936 1000 142607336 285213672\n'
        self.assertEqual(avx.check_layout(header + row), 1)
        with self.assertRaises(ValueError):
            avx.check_layout(header + row, 1000000)
        for bad in (row.replace('23 12', '23 20'), row.replace('142607336', '1001'),
                    row.replace('0 23', '1 23'), row + row):
            with self.assertRaises(ValueError):
                avx.check_layout(header + bad)

    def test_pack_ranges_are_independent_and_truncation_fails(self):
        with tempfile.TemporaryDirectory() as d:
            pack = Path(d) / 'pack'
            pack.write_bytes(b'!abc!def!ghi')
            with patch.object(avx, 'RANGE_LENGTHS', (3, 3, 3)):
                original = avx.range_digests(pack, [1, 5, 9])
                self.assertEqual(len(set(original)), 3)
                pack.write_bytes(b'!abc!dXf!ghi')
                changed = avx.range_digests(pack, [1, 5, 9])
                self.assertEqual(original[0], changed[0])
                self.assertNotEqual(original[1], changed[1])
                self.assertEqual(original[2], changed[2])
                pack.write_bytes(b'!abc!def!gh')
                with self.assertRaises(ValueError):
                    avx.range_digests(pack, [1, 5, 9])

    def test_warm_reuse_regression_blocks_candidate(self):
        rows = self.bracket()
        for triple in rows:
            triple[1][9] = 1.04
        self.assertFalse(avx.decide(rows)['passed'])

    def test_parity_checks_full_bytes_and_lengths(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / 'a', Path(d) / 'b'
            a.write_bytes(b'abc')
            b.write_bytes(b'abc')
            self.assertTrue(avx.parity_equal(a, b, 3))
            b.write_bytes(b'abd')
            self.assertFalse(avx.parity_equal(a, b, 3))
            b.write_bytes(b'abcd')
            self.assertFalse(avx.parity_equal(a, b, 3))

    def test_cache_size_requires_known_permitted_topology(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'cpu0/cache/index0'
            p.mkdir(parents=True)
            (p / 'type').write_text('Unified')
            (p / 'level').write_text('3')
            (p / 'size').write_text('32M')
            self.assertEqual(avx.cache_size(d, [0]), 32 * 1024**2)
            with self.assertRaises(ValueError):
                avx.cache_size(d, [0, 1])
            (p / 'size').write_text('unknown')
            with self.assertRaises(ValueError):
                avx.cache_size(d, [0])


if __name__ == '__main__':
    unittest.main()
