"""Offline imports and fail-closed research GPU admission."""
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from gpu_data_root import require_shared_data_root


class ResearchDataRootTests(unittest.TestCase):
    def test_offline_panel_import_without_data_root(self):
        env = dict(os.environ)
        env.pop('INFER_DATA_DIR', None)
        subprocess.run(
            [sys.executable, '-B', '-c', 'import deep256_panel'],
            cwd=Path(__file__).resolve().parent, env=env, check=True,
            capture_output=True, text=True,
        )

    def test_gpu_admission_requires_explicit_root(self):
        with patch.dict(os.environ, {}, clear=True), patch('gpu_data_root.subprocess.check_output') as manager:
            with self.assertRaises((KeyError, ValueError)):
                require_shared_data_root()
            manager.assert_not_called()

    def test_gpu_worker_entry_rejects_missing_root_before_work(self):
        compare = types.ModuleType('compare')
        compare.guarded = compare.live = None
        seal = types.ModuleType('seal')
        seal.base = Path('/dev/null')
        seal.idle = seal.key = seal.model = None
        script = Path(__file__).with_name('accept.py')
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            sys.modules, {'compare': compare, 'seal': seal}
        ), patch.object(sys, 'argv', [str(script), 'needle-worker', '/dev/null']):
            with self.assertRaises((KeyError, ValueError)):
                runpy.run_path(str(script), run_name='__main__')

    def test_gpu_admission_rejects_mismatched_manager_root(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            with patch.dict(os.environ, {'INFER_DATA_DIR': first}), patch(
                'gpu_data_root.subprocess.check_output', return_value=f'INFER_DATA_DIR={second}\n'
            ):
                with self.assertRaises(ValueError):
                    require_shared_data_root()

    def test_gpu_admission_accepts_matching_manager_root(self):
        with tempfile.TemporaryDirectory() as root:
            with patch.dict(os.environ, {'INFER_DATA_DIR': root}), patch(
                'gpu_data_root.subprocess.check_output', return_value=f'INFER_DATA_DIR={root}\n'
            ):
                require_shared_data_root()


if __name__ == '__main__':
    unittest.main()
