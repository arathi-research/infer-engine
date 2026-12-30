import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import native_study_capture as capture


class StudyCaptureTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.output = self.folder/'output.jsonl'
        self.study = self.folder/'study.jsonl'
        self.logits = self.folder/'study.jsonl.logits'
        self.output.write_bytes(b'{}\n')
        self.study.write_bytes(b'{}\n')
        with self.logits.open('wb') as out:
            out.truncate(5 * 248320 * 4)
        for path in (self.output, self.study, self.logits):
            path.chmod(0o600)

    def test_round_trip(self):
        seals = capture.seal(self.folder)
        data = capture.read(self.folder, seals)
        self.assertEqual(data['output'], b'{}\n')
        self.assertEqual(data['study'], b'{}\n')
        self.assertEqual(data['logits'], bytes(5 * 248320 * 4))
        for path in (self.output, self.study, self.logits):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o400)

    def test_rejects_bad_size_and_empty_study(self):
        with self.logits.open('r+b') as out:
            out.truncate(5 * 248320 * 4 - 1)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)
        with self.logits.open('r+b') as out:
            out.truncate(5 * 248320 * 4 + 1)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)
        with self.logits.open('r+b') as out:
            out.truncate(5 * 248320 * 4)
        self.study.write_bytes(b'')
        with self.assertRaises(ValueError):
            capture.seal(self.folder)

    def test_rejects_links_before_sealing(self):
        other = self.folder/'other'
        self.study.rename(other)
        self.study.symlink_to(other)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)
        self.study.unlink()
        os.link(other, self.study)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o600)

    def test_rejects_stale_or_unsealed_capture(self):
        seals = capture.seal(self.folder)
        self.output.chmod(0o600)
        with self.assertRaises(ValueError):
            capture.read(self.folder, seals)
        self.output.write_bytes(b'[]\n')
        self.output.chmod(0o400)
        with self.assertRaises(ValueError):
            capture.read(self.folder, seals)
        with self.assertRaises(ValueError):
            capture.read(self.folder, {'output': '0' * 64})

    def test_rejects_replaced_path_during_read(self):
        seals = capture.seal(self.folder)
        replacement = self.folder/'replacement'
        replacement.write_bytes(b'{}\n')
        replacement.chmod(0o400)
        original = os.read

        def swap(fd, size):
            data = original(fd, size)
            if replacement.exists():
                replacement.replace(self.output)
            return data

        with patch.object(capture.os, 'read', side_effect=swap), self.assertRaises(ValueError):
            capture.read(self.folder, seals)


if __name__ == '__main__':
    unittest.main()
