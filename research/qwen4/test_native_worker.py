import unittest
from unittest.mock import patch

import native_worker as worker


class RowsTest(unittest.TestCase):
    def test_multiple_objects(self):
        self.assertEqual(worker._rows(b'{"text":"D"}\n{"ids":[1]}\n', 2),
                         [{'text': 'D'}, {'ids': [1]}])

    def test_rejects_duplicate_keys_at_any_depth(self):
        for payload in (b'{"x":1,"x":2}\n', b'{"nested":{"x":1,"x":2}}\n'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                worker._rows(payload, 1)

    def test_rejects_bad_evidence(self):
        for payload, count in ((b'{}\n', 2), (b'{}', 1), (b'[]\n', 1),
                               (b'{"x":NaN}\n', 1), (b'{}\n{}\n', 1),
                               (b'{broken}\n', 1)):
            with self.subTest(payload=payload, count=count), self.assertRaises(ValueError):
                worker._rows(payload, count)


class ReceiveTest(unittest.TestCase):
    class Stream:
        def fileno(self):
            return 7

    class Process:
        stdout = None

    def receive(self, chunks, marker=b'D', rows=2, limit=100):
        proc = self.Process()
        proc.stdout = self.Stream()
        seen = []
        with patch.object(worker.select, 'select', return_value=([proc.stdout], [], [])), \
             patch.object(worker.os, 'read', side_effect=chunks):
            result = worker._receive(proc, marker, limit, rows, 10, lambda: seen.append(1), lambda: 0)
        self.assertTrue(seen)
        return result

    def test_split_multiple_rows_and_marker(self):
        self.assertEqual(self.receive([b'{"x":"D"}\n', b'{}\n', b'D']), b'{"x":"D"}\n{}\n')

    def test_rejects_extra_rows_before_grant(self):
        with self.assertRaises(ValueError):
            self.receive([b'{}\n{}\n{}\nD'])

    def test_rejects_early_exit(self):
        with self.assertRaises(EOFError):
            self.receive([b'{}\n', b''])

    def test_rejects_oversize(self):
        with self.assertRaises(ValueError):
            self.receive([b'123456'], limit=4)

    def test_rejects_bad_checkpoint(self):
        with self.assertRaises(ValueError):
            self.receive([b'RG'], marker=b'R', limit=0)

    def test_timeout(self):
        proc = self.Process()
        proc.stdout = self.Stream()
        with self.assertRaises(TimeoutError):
            worker._receive(proc, b'R', 0, 1, 0, lambda: None, lambda: 0)


if __name__ == '__main__':
    unittest.main()
