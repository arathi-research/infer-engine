import json
from pathlib import Path
import shutil
import subprocess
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
        subprocess.run(
            [compiler, "-std=c++17", "-O3", "-ffp-contract=off", source, "-o", cls.probe],
            check=True,
            timeout=30,
        )

    def test_signed_extremes_and_scalar_parity_without_timing(self):
        data = json.loads(subprocess.check_output([self.probe, "--check"], timeout=5))
        # Every weight dequantizes to 15 * 63 - 63; neither sign may saturate.
        self.assertEqual(data["signed_extremes"], [256 * (15 * 63 - 63) * v for v in (-128, 127)])
        self.assertNotIn("warm", data)
        self.assertNotIn("rotating", data)
        if data["baseline"] == "scalar":
            self.assertIsNone(data["candidate"])

    def test_invalid_arguments_never_start_measurement(self):
        for args in (("--unknown",), ("--check", "extra")):
            with self.subTest(args=args):
                result = subprocess.run([self.probe, *args], capture_output=True, timeout=5)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, b"")
                self.assertIn(b"usage:", result.stderr)


if __name__ == "__main__":
    unittest.main()
