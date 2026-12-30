import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import native_session_capture as capture
import native_study_capture as study_capture


class SessionCaptureTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name).resolve()
        self.output = self.folder / 'output.jsonl'
        self.output.write_bytes(b'{}\n')
        self.output.chmod(0o600)

    def test_round_trip(self):
        seals = capture.seal(self.folder)
        self.assertEqual(capture.read(self.folder, seals), {'output': b'{}\n'})
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o400)

    def test_rejects_empty_and_oversized(self):
        for size in (0, (4 << 20) + 1):
            with self.output.open('wb') as out:
                out.truncate(size)
            with self.assertRaises(ValueError):
                capture.seal(self.folder)

    def test_rejects_links(self):
        other = self.folder / 'other'
        self.output.rename(other)
        self.output.symlink_to(other)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)
        self.output.unlink()
        os.link(other, self.output)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)

    def test_rejects_altered_and_unsealed_output(self):
        seals = capture.seal(self.folder)
        self.output.chmod(0o600)
        with self.assertRaises(ValueError):
            capture.read(self.folder, seals)
        self.output.write_bytes(b'[]\n')
        self.output.chmod(0o400)
        with self.assertRaises(ValueError):
            capture.read(self.folder, seals)

    def test_rejects_unsafe_seals(self):
        seals = capture.seal(self.folder)
        for invalid in (None, {}, {'output': '0' * 63},
                        {'output': 'G' * 64}, {'output': 'A' * 64},
                        {'output': seals['output'], 'study': '0' * 64}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                capture.read(self.folder, invalid)

    def test_rejects_replacement_during_read(self):
        seals = capture.seal(self.folder)
        replacement = self.folder / 'replacement'
        replacement.write_bytes(b'{}\n')
        replacement.chmod(0o400)
        original = os.read

        def swap(fd, size):
            data = original(fd, size)
            if replacement.exists():
                replacement.replace(self.output)
            return data

        with patch.object(study_capture.os, 'read', side_effect=swap), self.assertRaises(ValueError):
            capture.read(self.folder, seals)

    def test_rejects_directory_and_file_modes(self):
        self.output.chmod(0o644)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)
        self.output.chmod(0o600)
        self.folder.chmod(0o755)
        self.addCleanup(self.folder.chmod, 0o700)
        with self.assertRaises(ValueError):
            capture.seal(self.folder)


if __name__ == '__main__':
    unittest.main()
