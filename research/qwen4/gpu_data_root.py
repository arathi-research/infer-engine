"""Fail closed if research and the user service manager disagree on the GPU lock root."""
import os
from pathlib import Path
import subprocess


def require_shared_data_root():
    root = Path(os.environ['INFER_DATA_DIR'])
    if not root.is_absolute():
        raise ValueError('INFER_DATA_DIR must be absolute')
    manager = subprocess.check_output(
        ['systemctl', '--user', 'show-environment'], text=True, timeout=10
    )
    values = [line.partition('=')[2] for line in manager.splitlines()
              if line.startswith('INFER_DATA_DIR=')]
    if len(values) != 1 or not values[0] or not Path(values[0]).is_absolute():
        raise ValueError('user manager must define an absolute INFER_DATA_DIR')
    if root.resolve(strict=True) != Path(values[0]).resolve(strict=True):
        raise ValueError('INFER_DATA_DIR differs from the user manager GPU lock root')
