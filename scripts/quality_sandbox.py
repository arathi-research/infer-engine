#!/usr/bin/env python3
"""Trusted checks execute only inside a user cgroup and a networkless bubblewrap."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import selectors
import shutil
import signal
import stat
import subprocess
import time
import uuid

CAPTURE_BYTES = 65536
WRAPPER = r'''
import os, pathlib, resource, shutil, subprocess, sys
resource.setrlimit(resource.RLIMIT_AS, (768 * 1024**2, 768 * 1024**2))
resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
resource.setrlimit(resource.RLIMIT_FSIZE, (32 * 1024 * 1024, 32 * 1024 * 1024))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
for base, dirs, files in os.walk('/input', followlinks=False):
    rel = pathlib.Path(base).relative_to('/input')
    target = pathlib.Path('/work') / rel
    target.mkdir(parents=True, exist_ok=True)
    for name in dirs + files:
        if (pathlib.Path(base) / name).is_symlink():
            raise SystemExit('symlink input denied')
    for name in files:
        shutil.copyfile(pathlib.Path(base) / name, target / name)
pathlib.Path('/work/build').mkdir(exist_ok=True)
os.chdir('/work')
try:
    result = subprocess.run(sys.argv[1:], stdin=subprocess.DEVNULL, timeout=25)
except subprocess.TimeoutExpired:
    print('QUALITY_CHECK_TIMEOUT', file=sys.stderr, flush=True)
    raise SystemExit(124)
if result.returncode in (-9, -24):
    print('QUALITY_CHECK_TIMEOUT', file=sys.stderr, flush=True)
    raise SystemExit(124)
raise SystemExit(result.returncode)
'''


class SandboxUnavailable(RuntimeError):
    pass


def _tree_digest(root: Path) -> str:
    digest = hashlib.sha256()
    if root.is_symlink() or not root.is_dir():
        raise SandboxUnavailable('sandbox root must be a real directory')
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in sorted(dirs + files):
            path = Path(base) / name
            mode = path.lstat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise SandboxUnavailable('symlink or special fixture file denied')
            digest.update(str(path.relative_to(root)).encode())
            digest.update(b'\0')
            if stat.S_ISREG(mode):
                digest.update(path.read_bytes())
    return digest.hexdigest()


def sandbox_command(workspace: Path, checks: Path, argv: list[str], unit: str) -> list[str]:
    if not shutil.which('bwrap') or not shutil.which('systemd-run'):
        raise SandboxUnavailable('bwrap and user-systemd cgroups are required')
    command = ['systemd-run', '--user', '--wait', '--pipe', '--collect', '--quiet',
               '--unit=' + unit, '--property=MemoryMax=1G', '--property=MemorySwapMax=0',
               '--property=TasksMax=64',
               '--property=RuntimeMaxSec=30s', '--property=KillMode=control-group',
               'bwrap', '--unshare-all', '--die-with-parent', '--new-session', '--clearenv',
               '--setenv', 'PATH', '/usr/bin:/bin', '--setenv', 'HOME', '/nonexistent',
               '--setenv', 'LANG', 'C.UTF-8', '--setenv', 'PYTHONDONTWRITEBYTECODE', '1',
               '--setenv', 'TMPDIR', '/work']
    for path in ('/usr', '/bin', '/lib', '/lib64'):
        if Path(path).exists():
            command.extend(['--ro-bind', path, path])
    # Debian's compiler alias crosses /etc, which is intentionally not mounted.
    compiler_alias = Path('/etc/alternatives/c++')
    if compiler_alias.is_symlink():
        compiler = compiler_alias.resolve(strict=True)
        if not compiler.is_relative_to('/usr'):
            raise SandboxUnavailable('compiler alternative is outside the read-only runtime')
        command.extend(['--symlink', str(compiler), str(compiler_alias)])
    command.extend(['--proc', '/proc', '--dev', '/dev', '--size', '67108864', '--tmpfs', '/work',
                    '--ro-bind', str(workspace), '/input', '--ro-bind', str(checks), '/checks',
                    '--chdir', '/work', '/usr/bin/python3', '-I', '-c', WRAPPER, *argv])
    return command


def run_check(task: dict, workspace: Path, name: str) -> dict:
    """Run manifest-owned argv; model text never supplies commands or mount paths."""
    definition = task.get('checks', {}).get(name)
    if not isinstance(definition, dict):
        return {'ok': False, 'error': 'PATH_DENIED'}
    argv = definition.get('argv')
    if not isinstance(argv, list) or not argv or not all(isinstance(v, str) and '\0' not in v for v in argv):
        raise SandboxUnavailable('invalid trusted check argv')
    workspace = Path(workspace).absolute()
    checks = Path(task.get('_checks_dir') or Path(task.get('_manifest_dir', '')) / 'tasks' / task['id'] / 'checks').absolute()
    before = (_tree_digest(workspace), _tree_digest(checks))
    campaign = ''.join(c for c in os.environ.get('QUALITY_CAMPAIGN_ID', 'standalone') if c.isalnum())[:40]
    unit = 'quality-' + campaign + '-check-' + uuid.uuid4().hex
    command = sandbox_command(workspace, checks, argv, unit)
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               stdin=subprocess.DEVNULL, start_new_session=True)
    selector = selectors.DefaultSelector()
    selector.register(process.stdout, selectors.EVENT_READ, 'stdout')
    selector.register(process.stderr, selectors.EVENT_READ, 'stderr')
    captured = {'stdout': bytearray(), 'stderr': bytearray()}
    total = 0
    truncated = False
    timed_out = False
    deadline = time.monotonic() + 40
    try:
        while selector.get_map():
            if time.monotonic() >= deadline:
                timed_out = True
                break
            for key, _ in selector.select(min(0.2, max(0, deadline - time.monotonic()))):
                data = os.read(key.fileobj.fileno(), 8192)
                if not data:
                    selector.unregister(key.fileobj)
                    continue
                room = max(0, CAPTURE_BYTES - total)
                captured[key.data].extend(data[:room])
                total += min(room, len(data))
                truncated |= len(data) > room
        if not timed_out:
            process.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        # Stop the owned cgroup, not just the systemd-run client: descendants must die.
        if process.poll() is None or timed_out:
            stopped = subprocess.run(['systemctl', '--user', 'stop', unit], stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15)
            if stopped.returncode:
                raise SandboxUnavailable('cannot stop owned sandbox cgroup')
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)
        selector.close()
        process.stdout.close()
        process.stderr.close()
    after = (_tree_digest(workspace), _tree_digest(checks))
    timed_out |= process.returncode == 124 or b'QUALITY_CHECK_TIMEOUT' in captured['stderr']
    if before != after:
        raise SandboxUnavailable('read-only sandbox input/check integrity violation')
    result = {'ok': process.returncode == 0 and not timed_out,
              'exit_code': process.returncode,
              'stdout': captured['stdout'].decode('utf-8', errors='replace'),
              'stderr': captured['stderr'].decode('utf-8', errors='replace'),
              'output_truncated': truncated, 'sandbox_unit': unit,
              'input_sha256': before[0], 'checks_sha256': before[1]}
    if timed_out:
        result.update(ok=False, error='CHECK_TIMEOUT')
    elif process.returncode and any(marker in result['stderr'] for marker in
                                   ('Failed to connect to bus', 'bwrap:', 'Failed to start transient', 'Failed to set unit properties')):
        raise SandboxUnavailable('OS isolation unavailable: ' + result['stderr'][:1000])
    return result
