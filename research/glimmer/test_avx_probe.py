import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest


class AvxProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        compiler = shutil.which("c++")
        if not compiler:
            raise unittest.SkipTest("C++17 compiler unavailable")
        directory = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.probe = Path(directory) / "probe"
        source = Path(__file__).with_name("avx_probe.cpp")
        command = [compiler, "-std=c++17", "-O3", "-ffp-contract=off", source, "-o", cls.probe]
        if sys.platform == "linux":
            command.append("-ldl")
        subprocess.run(command, check=True, timeout=30)

    def test_signed_extremes_and_scalar_parity_without_timing(self):
        data = json.loads(subprocess.check_output([self.probe, "--check"], timeout=5))
        # Every weight dequantizes to 15 * 63 - 63; neither sign may saturate.
        self.assertEqual(data["signed_extremes"], [256 * (15 * 63 - 63) * v for v in (-128, 127)])
        self.assertNotIn("warm", data)
        self.assertNotIn("rotating", data)
        if data["baseline"] == "scalar":
            self.assertIsNone(data["candidate"])

    @unittest.skipUnless(
        sys.platform == "linux" and platform.machine() == "x86_64", "Linux x86-64 GGUF mapping"
    )
    def test_invalid_matrix_range_rejected_before_loading_stock(self):
        path = self.probe.with_suffix(".gguf")
        with path.open("wb") as stream:
            stream.write(b"GGUF\x03\0\0\0")
            stream.truncate(32 + 19968 * 26 * 144 - 1)
        for offset in ("0", "33", "-32", "32junk", str(2**64), str(2**64 - 32), "32"):
            with self.subTest(offset=offset):
                result = subprocess.run(
                    [self.probe, "--gguf", path, offset, "/missing.so"],
                    capture_output=True,
                    timeout=5,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(result.stdout, b"")
                self.assertIn(b"invalid", result.stderr)

    def test_invalid_arguments_never_start_measurement(self):
        for args in (("--unknown",), ("--check", "extra")):
            with self.subTest(args=args):
                result = subprocess.run([self.probe, *args], capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b"")
                self.assertIn(b"usage:", result.stderr)


if __name__ == "__main__":
    unittest.main()
