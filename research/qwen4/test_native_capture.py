import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import native_capture as capture


class CaptureTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.output = self.folder/'output.jsonl'
        self.trace = self.folder/'boundary.jsonl'
        self.head = self.folder/'boundary.jsonl.head'
        self.write(self.output, b'{}\n')
        self.write(self.trace, b'{"v":1}\n')
        self.write(self.head, b'\x00head\xff', 0o400)

    @staticmethod
    def write(path, data, mode=0o600):
        path.write_bytes(data)
        path.chmod(mode)

    def test_round_trip_and_sealed_modes(self):
        seals = capture.seal(self.folder)
        self.assertEqual(capture.read(self.folder, seals),
                         dict(output=b'{}\n', trace=b'{"v":1}\n', head=b'\x00head\xff'))
        for path in (self.output, self.trace, self.head):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o400)

    def test_read_requires_digests_and_sealed_modes(self):
        seals = capture.seal(self.folder)
        self.output.chmod(0o600)
        with self.assertRaises(ValueError):
            capture.read(self.folder, seals)
        self.write(self.output, b'[]\n', 0o400)
        with self.assertRaises(ValueError):
            capture.read(self.folder, seals)

    def test_rejects_symlink_and_hard_link(self):
        outside = self.folder/'other'
        self.head.rename(outside)
        self.head.symlink_to(outside)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)
        self.head.unlink()
        os.link(outside, self.head)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o600)

    def test_rejects_empty_close_witness(self):
        self.trace.write_bytes(b'')
        with self.assertRaises(ValueError):
            capture.seal(self.folder)

    def test_rejects_oversized_head(self):
        self.head.chmod(0o600)
        with self.head.open('r+b') as out:
            out.truncate(76 + 8192*48 + 1)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)

    def test_read_rejects_replaced_path_even_with_matching_bytes(self):
        seals = capture.seal(self.folder)
        replacement = self.folder/'replacement'
        self.write(replacement, b'{}\n', 0o400)
        real_read = os.read

        def swap(fd, size):
            data = real_read(fd, size)
            if replacement.exists():
                replacement.replace(self.output)
            return data

        with patch.object(capture.os, 'read', side_effect=swap), self.assertRaises(ValueError):
            capture.read(self.folder, seals)


if __name__ == '__main__':
    unittest.main()
