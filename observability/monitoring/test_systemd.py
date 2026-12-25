"""Offline validation of the optional user socket unit."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class SocketUnitTest(unittest.TestCase):
    @unittest.skipUnless(shutil.which('systemd-analyze'), 'systemd-analyze is required')
    def test_tailnet_socket_is_valid_without_a_drop_in(self):
        socket = Path(__file__).resolve().parents[1] / 'systemd/strata-observe-tailnet.socket'
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, XDG_CONFIG_HOME=directory, XDG_DATA_HOME=directory,
                       XDG_RUNTIME_DIR=directory)
            result = subprocess.run(['systemd-analyze', '--user', 'verify', str(socket)],
                                    capture_output=True, text=True, timeout=15, env=env)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
