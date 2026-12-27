import tempfile
from pathlib import Path
import unittest

from deep256_vnni_build import parity_bytes, parity_equal, verify_archive


class ArchiveVerificationTests(unittest.TestCase):
    def setUp(self):
        self.names = ['a.o', 'dot_avx2.cpp.o', 'z.o']
        self.original = {'a.o': b'first', 'dot_avx2.cpp.o': b'old', 'z.o': b'last'}
        self.candidate = dict(self.original, **{'dot_avx2.cpp.o': b'new'})

    def verify(self, names=None):
        verify_archive(self.names, self.names if names is None else names, 'dot_avx2.cpp.o',
                       self.original.__getitem__, self.candidate.__getitem__, b'new')

    def test_only_target_member_may_change(self):
        self.verify()
        self.candidate['z.o'] = b'corrupt'
        with self.assertRaises(ValueError):
            self.verify()

    def test_wrong_replacement_rejected(self):
        self.candidate['dot_avx2.cpp.o'] = b'old'
        with self.assertRaises(ValueError):
            self.verify()

    def test_reordering_missing_and_duplicate_are_rejected(self):
        for names in (self.names[::-1], self.names[:-1], self.names + [self.names[0]]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.verify(names)
        self.names = ['a.o', 'dot_avx2.cpp.o', 'dot_avx2.cpp.o']
        with self.assertRaises(ValueError):
            self.verify()


class ParityTests(unittest.TestCase):
    def test_schedule_size_and_invalid_width(self):
        rows = [[1]] * 128
        baseline = parity_bytes(rows, True)
        altered = rows[:-1] + [[2]]
        self.assertEqual(parity_bytes(altered, True) - baseline, 2048 * 4)
        self.assertEqual(parity_bytes([[2]] + rows[1:], True), baseline)
        self.assertEqual(parity_bytes([[2]] + rows[1:], False) - parity_bytes(rows, False), 2048 * 4)
        self.assertGreater(parity_bytes(rows, False), baseline)
        for invalid in (rows[:-1], [[0]] + rows[1:], [[7]] + rows[1:]):
            with self.assertRaises(ValueError):
                parity_bytes(invalid, True)

    def test_requires_disjoint_complete_identical_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / 'a', Path(d) / 'b'
            a.write_bytes(b'1234')
            b.write_bytes(b'1234')
            self.assertTrue(parity_equal(a, b, 4))
            self.assertFalse(parity_equal(a, a, 4))
            self.assertFalse(parity_equal(a, b, 5))
            b.write_bytes(b'12x4')
            self.assertFalse(parity_equal(a, b, 4))
            b.write_bytes(b'123')
            self.assertFalse(parity_equal(a, b, 4))


if __name__ == '__main__':
    unittest.main()
