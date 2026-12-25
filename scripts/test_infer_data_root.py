#!/usr/bin/env python3
"""Exercise shared-root admission without a systemd user session or GPU."""
import fcntl
import importlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parent


class SharedDataRootTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        self.other = self.root / 'other'
        self.other.mkdir()
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        systemctl = self.bin / 'systemctl'
        systemctl.write_text('#!/bin/sh\n[ "$1 $2" = "--user show-environment" ] || exit 99\nprintf "INFER_DATA_DIR=%s\\n" "$TEST_MANAGER_ROOT"\n')
        systemctl.chmod(0o755)
        self.env = dict(os.environ, HOME=str(self.root), PATH=f'{self.bin}:/usr/bin:/bin',
                        TEST_MANAGER_ROOT=str(self.data), ENGINE_STATE_FILE=str(self.root / 'state'),
                        SGLANG_CAMPAIGN_POINTER=str(self.root / 'missing-pointer'))
        self.env.pop('INFER_DATA_DIR', None)

    def switch(self, value, manager=None, command='help'):
        env = self.env.copy()
        if value is not None:
            env['INFER_DATA_DIR'] = str(value)
        if manager is not None:
            env['TEST_MANAGER_ROOT'] = str(manager)
        return subprocess.run(['/bin/bash', str(SCRIPTS / 'switch-engine.sh'), command],
                              env=env, text=True, capture_output=True, timeout=5)

    def test_switch_rejects_missing_relative_nonexistent_and_mismatch(self):
        for value, manager in ((None, self.data), ('relative', self.data),
                               (self.root / 'missing', self.data), (self.data, self.other)):
            with self.subTest(value=value, manager=manager):
                result = self.switch(value, manager)
                self.assertNotEqual(result.returncode, 0)
                self.assertNotIn('Usage:', result.stdout)

    def test_switch_accepts_matching_canonical_root(self):
        alias = self.root / 'alias'
        alias.symlink_to(self.data, target_is_directory=True)
        result = self.switch(alias)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('Usage:', result.stdout)

    def test_switch_respects_existing_campaign_lock(self):
        campaign = self.data / 'inference-skill-20261117'
        campaign.mkdir()
        lock = campaign / '.next128-gpu-campaign.lock'
        with lock.open('w') as held:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
            result = self.switch(self.data, command='infer')
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / 'state').exists())

    def test_installer_root_requires_matching_manager(self):
        sys.path.insert(0, str(SCRIPTS))
        self.addCleanup(sys.path.remove, str(SCRIPTS))
        with patch.dict(os.environ, {'INFER_DATA_DIR': str(self.data)}):
            spec = importlib.util.spec_from_file_location('quality_runtime_test', SCRIPTS / 'quality-runtime.py')
            runtime = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runtime)
            with patch.object(runtime, 'systemctl', return_value=SimpleNamespace(stdout=f'INFER_DATA_DIR={self.data}\n')):
                self.assertEqual(runtime.shared_data_dir(), self.data)
            with patch.object(runtime, 'systemctl', return_value=SimpleNamespace(stdout=f'INFER_DATA_DIR={self.other}\n')):
                with self.assertRaises(runtime.Blocked):
                    runtime.shared_data_dir()

    def test_cpu_guard_rejects_mismatch_and_respects_same_lock(self):
        sys.path.insert(0, str(SCRIPTS))
        self.addCleanup(sys.path.remove, str(SCRIPTS))
        with patch.dict(os.environ, {'INFER_DATA_DIR': str(self.data)}):
            guard = importlib.import_module('coding_cpu_guard')
        campaign = self.data / 'inference-skill-20261117'
        campaign.mkdir()
        campaign_lock = campaign / '.next128-gpu-campaign.lock'
        switch_lock = self.root / 'switch.lock'
        campaign_lock.touch()
        switch_lock.touch()
        with patch.object(guard, 'LOCKS', (campaign_lock, switch_lock)), \
             patch.dict(os.environ, {'INFER_DATA_DIR': str(self.data)}):
            with patch.object(guard, 'cmd', return_value=f'INFER_DATA_DIR={self.other}\n'):
                with self.assertRaises(guard.GuardError), guard.locks():
                    pass
            with patch.object(guard, 'cmd', return_value=f'INFER_DATA_DIR={self.data}\n'):
                with guard.locks():
                    result = self.switch(self.data, command='infer')
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((self.root / 'state').exists())
                    with campaign_lock.open('r') as contender:
                        with self.assertRaises(BlockingIOError):
                            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with campaign_lock.open('r') as held:
                    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    with self.assertRaises(guard.GuardError), guard.locks():
                        pass


if __name__ == '__main__':
    unittest.main()
