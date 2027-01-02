#!/usr/bin/env python3
"""Fail-closed, single-GPU quality128 campaign controller (stdlib only).

The parent owns human/blind reviews and production acceptance. Evidence references
are {path, sha256}; all evidence lives below --run-root. gates.json contains
schema_version=1, campaign_id, and checks mapping fixture_gold, broken_fixtures,
sandbox_isolation, sandbox_limits to passed evidence references. final-proof.json
uses the same shape and FINAL_GATES below. No evidence is synthesized by this CLI.
Matrix phases are --phase qualify (default), screen, pair, final; pair additionally
requires --round 1..3. Configurations are fixed, not arbitrary argument overrides.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import socket
import stat
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid

import quality_native_evidence as native_evidence
import quality_sglang_evidence as sglang_evidence
import handoff_resources as handoff
import picker_paging

HOME = Path.home()
SOURCE = HOME / 'dev/infer-server'
APP = HOME / 'app/infer-server'
BUNDLE = HOME / '.local/share/strata/terminal/0.1.45.3'
CONFIG = HOME / '.config/strata'
STATE = HOME / '.local/state/strata'
UNITS = HOME / '.config/systemd/user'
QUALITY_CONFIG = CONFIG / 'quality128.json'
FALLBACK_PRESET = CONFIG / 'launch-presets/qwen3-8-flash-q2_0-128k.json'
FALLBACK_CONFIG = STATE / 'launch/qwen3-8-flash-q2_0-128k.json'
FALLBACK_UNIT = 'strata-flash.service'
IQ3_UNIT = 'strata-iq3.service'
BOOT_SELECTOR_UNIT = 'strata-default.service'
IQ3_MODEL = 'qwen3.8-flash-next-iq3_xxs'
IQ3_NAME = 'Qwen3.8-Flash-IQ3_XXS-128K'
IQ3_SLUG = 'qwen3-8-flash-iq3_xxs-128k'
IQ3_PRESET = CONFIG / 'launch-presets' / (IQ3_SLUG + '.json')
IQ3_CONFIG = STATE / 'launch' / (IQ3_SLUG + '.json')
QUALITY_UNIT = 'strata-quality.service'
ROUTER_UNIT = 'infer-context-router.service'
INFER_UNIT = 'infer-qwen.service'
SGLANG_UNIT = 'sglang-quality.service'
SGLANG_CONFIG = CONFIG / 'sglang-quality.json'
SGLANG_CAMPAIGN_POINTER = CONFIG / 'sglang-quality-campaign.json'
PRODUCTION_UNITS = (FALLBACK_UNIT, QUALITY_UNIT, SGLANG_UNIT, INFER_UNIT, ROUTER_UNIT)
LOCAL_UNIT = 'picker-local.service'
STOCK_TARGETS = ('q2', 'sglang', 'iq3', 'infer', 'strata')
PICKER_TARGET_UNITS = {'q2': FALLBACK_UNIT, 'sglang': SGLANG_UNIT, 'iq3': IQ3_UNIT}
FINAL_GATES = ('unit_enablement', 'exclusive_gpu_listener', 'identity_context',
               'startup_flags', 'wrong_bearer', 'production_C02', 'production_R01',
               'production_S128_A', 'router_status_models', 'router_stream',
               'router_nonstream', 'router_auth', 'router_unavailable_no_replay',
               'browser_Q2_quality_roundtrip', 'service_restart', 'infer_transition', 'cancel_before_headers', 'cancel_after_headers')
CORE_IDS = tuple(f'C{i:02}' for i in range(1, 5)) + tuple(f'T{i:02}' for i in range(1, 5))
SCREEN_IDS = ('C01', 'C02', 'T03', 'T04', 'R01', 'R02')
SEEDS = (17, 29, 43)
GIB = 1024 ** 3
TERMINAL = ('committed', 'restored')
FATAL = re.compile(r'CUDA.*out of memory|CUDA_ERROR_OUT_OF_MEMORY|cudaMalloc.*fail|fatal.*alloc|allocation.*fail', re.I)
EXPERT = re.compile(r'since the start RAM\s+\d+\s+blobs, files\s+(\d+)\s+blobs\s+([\d.]+)\s+MB read')


class Blocked(RuntimeError):
    pass


class ResourceFailure(Blocked):
    pass


def require(condition, message):
    if not condition:
        raise Blocked(message)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def strict_pairs(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f'duplicate JSON key: {key}')
        result[key] = value
    return result


def finite_float(value):
    number = float(value)
    require(math.isfinite(number), 'nonfinite JSON number')
    return number


def parse_json(text):
    return json.loads(text, object_pairs_hook=strict_pairs, parse_float=finite_float,
                      parse_constant=lambda value: (_ for _ in ()).throw(Blocked('nonfinite JSON')))


def load(path):
    return parse_json(Path(path).read_text(encoding='utf-8'))


def atomic(path, content, mode=0o600):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    data = content if isinstance(content, bytes) else content.encode('utf-8')
    temporary = path.with_name('.' + path.name + '.' + secrets.token_hex(8))
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        os.chmod(path, mode)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def save(path, value):
    atomic(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')


def append(path, value):
    path = Path(path)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        data = (json.dumps(value, sort_keys=True, allow_nan=False) + '\n').encode()
        offset = 0
        while offset < len(data):
            offset += os.write(fd, data[offset:])
        os.fsync(fd)
    finally:
        os.close(fd)


def command(argv, *, timeout=60, check=True, env=None, cwd=None):
    proc = subprocess.run([str(a) for a in argv], stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                          timeout=timeout, env=env, cwd=cwd)
    if check and proc.returncode:
        # Never echo command arguments: an installer/config may carry credentials.
        raise Blocked(f'{Path(str(argv[0])).name} failed ({proc.returncode}): {proc.stderr[-2000:]}')
    return proc


def systemctl(*args, check=True, timeout=120):
    return command(['/usr/bin/systemctl', '--user', *args], check=check, timeout=timeout)


def shared_data_dir():
    data = Path(os.environ.get('INFER_DATA_DIR', ''))
    manager = dict(line.split('=', 1) for line in systemctl('show-environment').stdout.splitlines() if '=' in line)
    manager_data = Path(manager.get('INFER_DATA_DIR', ''))
    require(data.is_absolute() and manager_data.is_absolute()
            and data.resolve(strict=True) == manager_data.resolve(strict=True) and data.is_dir(),
            'shared data directory differs from systemd user manager')
    return data.resolve(strict=True)


def unit_info(unit):
    properties = 'LoadState,ActiveState,SubState,ControlGroup,MainPID,ExecMainStatus,Result,InvocationID'
    if unit == LOCAL_UNIT:
        properties += ',Transient,ExecMainStartTimestampMonotonic'
    response = systemctl('show', '--all', unit, '--property=' + properties, check=False)
    return dict(line.split('=', 1) for line in response.stdout.splitlines() if '=' in line)


def boot_id():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def identity(pid):
    raw = Path(f'/proc/{pid}/stat').read_text()
    fields = raw[raw.rfind(')') + 2:].split()
    require(fields[0] not in ('Z', 'X'), f'process {pid} is not alive')
    require(Path(f'/proc/{pid}').stat().st_uid == os.getuid(), 'process owner mismatch')
    return {'pid': int(pid), 'starttime': int(fields[19]), 'boot_id': boot_id()}


def alive(record):
    if not isinstance(record, dict):
        return False
    try:
        return identity(record['pid']) == record
    except (OSError, KeyError, ValueError, Blocked):
        return False


def root_path(value):
    path = Path(value).expanduser().absolute()
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not path.is_symlink() and path.stat().st_uid == os.getuid(), 'unsafe campaign directory')
    os.chmod(path, 0o700)
    return path.resolve()


@contextlib.contextmanager
def locked(root):
    fd = os.open(root / 'campaign.lock', os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def state(root):
    return load(root / 'campaign.json')


def update(root, **values):
    current = state(root)
    current.update(values, updated_at=now())
    save(root / 'campaign.json', current)
    return current


def verify_controller_support(root):
    support = load(root / 'controller-support.json')
    required = {'controller.py', 'candidates.json', 'picker_paging.py', 'handoff_resources.py',
                'quality_native_evidence.py', 'quality-native-eval.py', 'quality_sglang_evidence.py',
                'quality-sglang-launch-v1.py', 'quality-sglang-evidence-pins.json', 'native-evaluator.py',
                'quality_sandbox.py'}
    require(set(support) == required and all(digest(root / name) == support[name] for name in required)
            and support['picker_paging.py'] == picker_paging.POLICY_DIGEST, 'frozen controller support changed')


def armed(root, *, lifecycle=True):
    current = state(root)
    support_path = root / 'controller-support.json'
    if current.get('production', {}).get('engine') == 'sglang':
        require(support_path.is_file(), 'SGLang campaign support was not frozen')
    if support_path.exists():
        verify_controller_support(root)
    require(current['mode'] == 'armed', f'campaign is {current["mode"]}, not armed')
    if lifecycle:
        require(alive(current.get('owner', {})), 'campaign owner identity lost')
        require(alive(current.get('supervisor', {})), 'campaign supervisor identity lost')
        if current.get('production', {}).get('engine') == 'sglang':
            require(alive(current.get('resource_sampler')), 'independent resource sampler identity lost')
        heartbeat = load(root / 'heartbeat.json')
        require(heartbeat['campaign_id'] == current['campaign_id'] and heartbeat['boot_id'] == boot_id(), 'heartbeat identity mismatch')
        require(0 <= time.monotonic() - heartbeat['monotonic'] <= 120, 'stale campaign heartbeat')
        require(unit_info(current['watchdog_timer']).get('ActiveState') == 'active', 'independent watchdog is not active')
    return current


def catalog(root=None):
    path = root / 'candidates.json' if root and (root / 'candidates.json').exists() else SOURCE / 'fixtures/quality128/candidates.json'
    data = load(path)
    require(data.get('schema_version') == 1 and data.get('context') == 131072, 'invalid candidate catalog')
    return data


def candidate(root, name):
    matches = [row for row in catalog(root)['candidates'] if row['id'] == name]
    require(len(matches) == 1, 'unknown candidate identity')
    return matches[0]


_production_lease_fd = None


@contextlib.contextmanager
def production_lease():
    """Same canonical lease as router requests and operator switches.

    Non-inheritable: systemd services never retain the controller's lease.
    Reentrant only in this process so promotion failure can restore immediately.
    """
    global _production_lease_fd
    if _production_lease_fd is not None:
        yield
        return
    path = Path(str(APP / '.engine-state') + '.switch.lock')
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        _production_lease_fd = fd
        yield
    finally:
        _production_lease_fd = None
        os.close(fd)


def leased_production(function):
    def call(*args, **kwargs):
        with production_lease():
            return function(*args, **kwargs)
    return call


def production_descriptor(root):
    native = {'engine': 'strata', 'unit': QUALITY_UNIT, 'config': str(QUALITY_CONFIG),
              'state_file': str(APP / '.engine-state')}
    descriptor = state(root).get('production', native)
    require(descriptor in (native, sglang_evidence.DESCRIPTOR), 'unallowlisted production descriptor')
    return descriptor


def snapshot_inputs():
    paths = [UNITS / name for name in PRODUCTION_UNITS]
    paths += [FALLBACK_PRESET, FALLBACK_CONFIG,
              CONFIG / 'profiles/launch-qwen3-8-flash-q2_0-128k.json',
              STATE / 'launch/qwen3-8-flash-q2_0-128k.tune.json',
              CONFIG / 'presets/history.jsonl', QUALITY_CONFIG, SGLANG_CONFIG, SGLANG_CAMPAIGN_POINTER]
    for tree in (SOURCE, APP):
        paths += [tree / '.engine-state', tree / 'infer-server.env', tree / 'scripts/switch-engine.sh',
                  tree / 'scripts/context-router.py', tree / 'scripts/quality-runtime.py',
                  tree / 'systemd/strata-quality.service']
        paths += [tree / 'scripts/quality_native_evidence.py', tree / 'scripts/quality-native-eval.py',
                  tree / 'scripts/handoff_resources.py',
                  tree / 'scripts/picker_paging.py',
                  tree / 'scripts/quality_sglang_evidence.py', tree / 'scripts/quality-sglang-launch-v1.py',
                  tree / 'scripts/test_quality_sglang_evidence.py',
                  tree / 'scripts/switch-context.sh', tree / 'scripts/switch-model.sh',
                  tree / 'scripts/ui-overlays/context-profile.js',
                  tree / '.ui-llama/infer-context-profile.js',
                  tree / 'systemd/sglang-quality.service']
    paths += [SOURCE / 'fixtures/quality128/candidates.json', sglang_evidence.evidence_pins_path()]
    for unit in PRODUCTION_UNITS:
        directory = UNITS / (unit + '.d')
        if directory.exists():
            paths += sorted(directory.glob('*.conf'))
    return paths


def snapshot(root, production_engine='strata', affected_files=()):
    with locked(root):
        old = load(root / 'snapshot.json') if (root / 'snapshot.json').exists() else None
        parent = load(root / 'parent-snapshot.json') if (root / 'parent-snapshot.json').exists() else {'files': [], 'units': {}}
        descriptor = (dict(sglang_evidence.DESCRIPTOR) if production_engine == 'sglang' else
                      {'engine': 'strata', 'unit': QUALITY_UNIT, 'config': str(QUALITY_CONFIG),
                       'state_file': str(APP / '.engine-state')})
        if (root / 'campaign.json').exists():
            require(production_descriptor(root) == descriptor, 'cannot change campaign production descriptor')
        additional = [Path(path).absolute() for path in affected_files]
        for path in additional:
            require(path.parent in {UNITS / (unit + '.d') for unit in PRODUCTION_UNITS}
                    and path.suffix == '.conf', 'extra snapshot paths must be selected production-unit dropins')
        document = old or {'schema_version': 1, 'created_at': now(), 'files': [], 'units': dict(parent['units'])}
        entries = {entry['path']: entry for entry in document['files']}
        for entry in parent['files']:
            if entry['path'] in entries:
                require(entries[entry['path']] == entry, 'conflicting original snapshots')
            else:
                entries[entry['path']] = entry
        for path in snapshot_inputs() + additional:
            if str(path) in entries:
                continue
            require(not path.is_symlink(), f'snapshot refuses symbolic link: {path}')
            entry = {'path': str(path), 'exists': path.exists(), 'saved_path': None, 'sha256': None, 'mode': None}
            if path.exists():
                require(path.is_file(), f'snapshot requires regular file: {path}')
                target = root / 'original' / str(path).lstrip('/')
                require(not target.exists(), 'refusing to overwrite saved original')
                atomic(target, path.read_bytes())
                entry.update(saved_path=str(target), sha256=digest(target), mode=stat.S_IMODE(path.stat().st_mode))
            entries[str(path)] = entry
        for entry in entries.values():
            if entry['exists']:
                saved = Path(entry['saved_path']).resolve()
                require(saved.is_relative_to(root) and digest(saved) == entry['sha256'], 'saved original hash mismatch')
                os.chmod(saved, 0o600)
        for unit in PRODUCTION_UNITS:
            if unit not in document['units']:
                document['units'][unit] = {op: systemctl(op, unit, check=False).stdout.strip() for op in ('is-enabled', 'is-active')}
        document['files'] = list(entries.values())
        save(root / 'snapshot.json', document)
        if not (root / 'campaign.json').exists():
            cid = uuid.uuid4().hex
            save(root / 'campaign.json', {'schema_version': 1, 'campaign_id': cid, 'mode': 'armed', 'created_at': now(),
                 'boot_id': boot_id(), 'units': {}, 'supervisor': None, 'owner': None, 'production_expected': False,
                 'production': descriptor,
                 'watchdog_timer': f'quality-{cid}-watchdog.timer', 'watchdog_service': f'quality-{cid}-watchdog.service'})
            atomic(root / 'controller.py', Path(__file__).read_bytes(), mode=0o400)
            atomic(root / 'candidates.json', (SOURCE / 'fixtures/quality128/candidates.json').read_bytes(), mode=0o400)
            support = {
                'handoff_resources.py': Path(__file__).with_name('handoff_resources.py'),
                'picker_paging.py': Path(__file__).with_name('picker_paging.py'),
                'quality_native_evidence.py': Path(__file__).with_name('quality_native_evidence.py'),
                'quality-native-eval.py': Path(__file__).with_name('quality-native-eval.py'),
                'quality_sglang_evidence.py': Path(__file__).with_name('quality_sglang_evidence.py'),
                'quality-sglang-launch-v1.py': Path(__file__).with_name('quality-sglang-launch-v1.py'),
                'quality-sglang-evidence-pins.json': sglang_evidence.evidence_pins_path(),
                'native-evaluator.py': SOURCE / 'scripts/eval-quality.py',
                'quality_sandbox.py': SOURCE / 'scripts/quality_sandbox.py',
            }
            for name, source in support.items():
                atomic(root / name, source.read_bytes(), mode=0o400)
            save(root / 'controller-support.json',
                 {name: digest(root / name) for name in (*support, 'controller.py', 'candidates.json')})
        return {'run_root': str(root), 'manifest': str(root / 'snapshot.json'), 'campaign_id': state(root)['campaign_id']}


def owned_name(root, kind):
    require(re.fullmatch(r'[a-z0-9-]+', kind) is not None, 'invalid unit kind')
    return f'quality-{state(root)["campaign_id"]}-{kind}-{secrets.token_hex(6)}.service'


def register_start(root, kind, argv, *, log_path, env=None, properties=(), deadline=0, lifecycle=True):
    """Serialize admission with restoring; systemd owns all descendants, not PIDs."""
    with locked(root):
        current = state(root) if kind == 'restore' else armed(root, lifecycle=lifecycle)
        if kind == 'restore':
            if current['mode'] == 'restored' or (current['mode'] == 'restoring' and alive(current.get('restorer'))):
                return None
            for name, record in current['units'].items():
                if record['kind'] == 'restore':
                    info = unit_info(name)
                    if info.get('ActiveState') in ('active', 'activating') and info.get('SubState') != 'exited':
                        return None
        require(current['mode'] in ('armed', 'restoring') if kind == 'restore' else current['mode'] == 'armed', 'campaign does not admit this operation')
        if kind == 'sampler':
            require(not any(record['kind'] == kind for record in current['units'].values()),
                    'resource sampler already registered; no restart permitted')
        if kind == 'operation':
            for unit, record in current['units'].items():
                if record['kind'] == 'operation':
                    require(unit_info(unit).get('ActiveState') not in ('active', 'activating', 'deactivating'), 'another campaign operation is running')
        name = owned_name(root, kind)
        current['units'][name] = {'kind': kind, 'registered_at': now(), 'status': 'starting'}
        save(root / 'campaign.json', current)
        if kind in ('operation', 'supervisor', 'restore', 'sampler'):
            env = dict(env or {}, QUALITY_OPERATION_UNIT=name, QUALITY_OPERATION_ENTRY=current['campaign_id'])
        atomic(log_path, b'')
        args = ['/usr/bin/systemd-run', '--user', '--quiet', '--unit=' + name,
                '--service-type=exec', '--property=KillMode=control-group', '--property=TimeoutStopSec=90',
                '--property=Restart=no', '--property=UMask=0077', '--property=WorkingDirectory=' + str(BUNDLE),
                '--property=StandardOutput=append:' + str(log_path), '--property=StandardError=append:' + str(log_path)]
        if kind not in ('worker', 'supervisor', 'sampler'):
            args.append('--property=RemainAfterExit=yes')
        args.append('--property=UnsetEnvironment=STRATA_ALLOW_UNPINNED')
        if deadline:
            args.append('--property=RuntimeMaxSec=' + str(deadline))
        if env:
            env_path = root / 'environment' / (name + '.env')
            lines = []
            for key, value in env.items():
                require(re.fullmatch(r'[A-Z_][A-Z_0-9]*', key) is not None, 'invalid environment name')
                require('\n' not in str(value) and '\r' not in str(value), 'multiline environment value')
                lines.append(key + '=' + json.dumps(str(value)))
            atomic(env_path, '\n'.join(lines) + '\n')
            args.append('--property=EnvironmentFile=' + str(env_path))
        args += ['--property=' + item for item in properties]
        args += ['--', *map(str, argv)]
        command(args, timeout=20)
        info = unit_info(name)
        require(info.get('LoadState') == 'loaded', 'transient unit was not created')
        current['units'][name].update(status='started', invocation_id=info.get('InvocationID'), control_group=info.get('ControlGroup'))
        save(root / 'campaign.json', current)
        return name


def cgroup_members(group):
    if not group:
        return []
    base = Path('/sys/fs/cgroup') / group.lstrip('/')
    require(base.resolve().is_relative_to('/sys/fs/cgroup'), 'invalid control group')
    pids = set()
    if base.exists():
        for path in [base / 'cgroup.procs', *base.glob('**/cgroup.procs')]:
            try:
                pids.update(int(pid) for pid in path.read_text().split())
            except FileNotFoundError:
                pass
    return sorted(pids)


def stop_unit(root, name):
    prefix = f'quality-{state(root)["campaign_id"]}-'
    require(name.startswith(prefix) and name.endswith('.service'), 'not a campaign-owned unit')
    info = unit_info(name)
    if info.get('LoadState') == 'not-found':
        return
    group = info.get('ControlGroup', '')
    systemctl('stop', name)
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        info = unit_info(name)
        if (info.get('ActiveState') in ('inactive', 'failed') or info.get('LoadState') == 'not-found') and not cgroup_members(group):
            return
        time.sleep(0.2)
    raise Blocked('owned cgroup did not release its processes')


def stop_owned(root, *, exclude=()):
    current = state(root)
    prefix = f'quality-{current["campaign_id"]}-'
    listed = systemctl('list-units', '--all', '--plain', '--no-legend', prefix + '*.service').stdout
    names = set(current['units'])
    for line in listed.splitlines():
        fields = line.split()
        if fields and fields[0].startswith(prefix):
            names.add(fields[0])
    protected = {current['watchdog_service'], os.environ.get('QUALITY_OPERATION_UNIT', ''), *exclude}
    protected.update(name for name, record in current['units'].items() if record['kind'] in ('supervisor', 'sampler'))
    # Stop operation/evaluator cgroups before workers so no work can restart them.
    for name in sorted(names, key=lambda n: ('-worker-' in n, n)):
        if name not in protected:
            stop_unit(root, name)


def wait_unit(root, name, *, guard=None, deadline=None, allowed_statuses=(0,)):
    while True:
        armed(root)
        if guard:
            guard.check()
        if deadline and time.monotonic() > deadline:
            stop_unit(root, name)
            raise Blocked('operation deadline exceeded')
        info = unit_info(name)
        if info.get('ActiveState') in ('inactive', 'failed') or info.get('SubState') == 'exited':
            require(info.get('Result') in ('success', 'exit-code') and int(info.get('ExecMainStatus', -1)) in allowed_statuses, 'owned operation failed; inspect private log')
            return
        require(info.get('LoadState') == 'loaded', 'owned operation disappeared')
        time.sleep(1)


def freeze_path(root, reference):
    require(isinstance(reference, dict) and set(('path', 'sha256')) <= reference.keys(), 'missing SHA-bound evidence reference')
    path = native_evidence.resolve(sys.modules[__name__], root, reference['path'])
    require(re.fullmatch('[0-9a-f]{64}', reference['sha256']) is not None and digest(path) == reference['sha256'], 'evidence digest mismatch')
    return path


def gates(root, filename, names):
    record = load(root / filename)
    require(record.get('schema_version') == 1 and record.get('campaign_id') == state(root)['campaign_id'], 'gate campaign mismatch')
    for name in names:
        item = record.get('checks', {}).get(name)
        require(isinstance(item, dict) and item.get('passed') is True, f'missing or failed gate: {name}')
        evidence = load(freeze_path(root, item))
        require(evidence.get('passed') is True, f'evidence does not prove gate: {name}')
        if name == 'infer_transition' and evidence.get('exercised') is not True:
            require(evidence.get('model_available') is False and evidence.get('conflict_wiring_verified') is True,
                    'unexercised infer transition requires unavailable-model and conflict evidence')
    return record


def install_watchdog(root):
    current = state(root)
    script = root / 'controller.py'
    escaped = '"' + str(root).replace('\\', '\\\\').replace('"', '\\"').replace('%', '%%') + '"'
    atomic(UNITS / current['watchdog_service'], '[Unit]\nDescription=Quality128 independent rollback watchdog\n[Service]\nType=oneshot\nUMask=0077\nExecStart=/usr/bin/python3 "' + str(script) + '" watchdog --run-root ' + escaped + '\nTimeoutStartSec=1200\nKillMode=control-group\n', 0o600)
    atomic(UNITS / current['watchdog_timer'], '[Unit]\nDescription=Quality128 rollback heartbeat monitor\n[Timer]\nOnActiveSec=10s\nOnUnitActiveSec=10s\nAccuracySec=1s\nUnit=' + current['watchdog_service'] + '\n[Install]\nWantedBy=timers.target\n', 0o600)
    systemctl('daemon-reload')
    systemctl('enable', '--now', current['watchdog_timer'])
    require(unit_info(current['watchdog_timer']).get('ActiveState') == 'active', 'watchdog timer failed')


def disarm(root):
    current = state(root)
    require(current['mode'] in TERMINAL, 'cannot disarm a nonterminal campaign')
    if (UNITS / current['watchdog_timer']).exists() or unit_info(current['watchdog_timer']).get('LoadState') == 'loaded':
        systemctl('disable', '--now', current['watchdog_timer'])
    # Do not stop the running watchdog: it may be the process completing restore.
    for name in (current['watchdog_timer'], current['watchdog_service']):
        (UNITS / name).unlink(missing_ok=True)
    systemctl('daemon-reload')
    for name, record in current['units'].items():
        if record['kind'] in ('supervisor', 'sampler') and name != os.environ.get('QUALITY_OPERATION_UNIT'):
            stop_unit(root, name)


PRODUCTION_RECOVERY = re.compile(r'sending the request again once|non[- ]?finite|recovery|CUDA.*out of memory|fatal.*allocation', re.I)
PRODUCTION_LOG = STATE / 'sglang-quality.engine.log'


def production_guard_failure(root, reasons, sample=None):
    """First failure is durable; a subsequent restore attempt cannot overwrite it."""
    with locked(root):
        path = root / 'production-guard-failure.json'
        if not path.exists():
            save(path, {'passed': False, 'at': now(), 'campaign_id': state(root)['campaign_id'],
                        'failures': reasons, 'sample': sample})


def guard_diagnostic(exc, phase):
    # Never serialize exception text, command arguments, frame locals, source
    # lines or raw response/log contents. Include callers of generic require().
    frames = []
    tb = exc.__traceback__
    while tb:
        code = tb.tb_frame.f_code
        name = Path(code.co_filename).name
        if name in ('controller.py', 'quality-runtime.py', 'handoff_resources.py', 'picker-local.py'):
            frames.append({'file': name, 'function': code.co_name, 'line': tb.tb_lineno})
        tb = tb.tb_next
    return {'phase': phase, 'kind': type(exc).__name__, 'frames': frames,
            'monotonic': time.monotonic(), 'status': 'incomplete_observation'}


def guard_exception(root, exc, phase):
    record = guard_diagnostic(exc, phase)
    production_guard_failure(root, [phase + ':' + record['kind']], record)
    append(root / 'production-guard-errors.jsonl', record)


def arm_production_guard(root, baseline):
    require(production_descriptor(root) == sglang_evidence.DESCRIPTOR, 'resource guard descriptor mismatch')
    require(not (root / 'production-guard-failure.json').exists(), 'production resource failure already recorded')
    path = root / 'production-guard.json'
    if path.exists():
        require(load(path)['baseline'] == baseline, 'cannot reset production resource baseline')
        return
    require(not PRODUCTION_LOG.is_symlink(), 'production log cannot be a symlink')
    fd = os.open(PRODUCTION_LOG, os.O_CREAT | os.O_APPEND | os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid(), 'production log is not owned regular file')
        os.fchmod(fd, 0o600)
    finally:
        os.close(fd)
    save(path, {'schema_version': 1, 'campaign_id': state(root)['campaign_id'], 'boot_id': boot_id(),
                'baseline': baseline, 'log_path': str(PRODUCTION_LOG), 'log_device': info.st_dev,
                'native_logs': handoff.native_windows(sys.modules[__name__]) if state(root).get('rehearsal_snapshot') else None,
                'production_config_sha256': digest(SGLANG_CONFIG),
                'log_inode': info.st_ino, 'log_offset': info.st_size, 'log_line_start': info.st_size,
                'last_sample_monotonic': time.monotonic()})


@contextlib.contextmanager
def production_guard_lock(root):
    fd = os.open(root / 'production-guard.lock', os.O_CREAT | os.O_RDWR | os.O_CLOEXEC, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def production_guard_sample(root):
    with production_guard_lock(root):
        return guarded_sample_locked(root)


def guarded_sample_locked(root):
    try:
        return _production_guard_sample(root)
    except ResourceFailure as exc:
        if not (root / 'production-guard-failure.json').is_file():
            guard_exception(root, exc, 'guard_exception')
        raise ResourceFailure('independent production guard failed') from None
    except Exception as exc:
        guard_exception(root, exc, 'guard_exception')
        raise ResourceFailure('independent production guard evidence unavailable') from None


def telemetry_units(current):
    return [name for name, record in current['units'].items()
            if record['kind'] in ('operation', 'client', 'browser', 'supervisor', 'sampler', 'restore')]


def _production_guard_sample(root):
    """One active-service observation, serialized with commit and final restore."""
    current = state(root)
    if current['mode'] != 'armed' or not current.get('production_expected'):
        return None
    guard = load(root / 'production-guard.json')
    require(guard['campaign_id'] == current['campaign_id'] and guard['boot_id'] == boot_id() and
            guard['log_path'] == str(PRODUCTION_LOG) and
            guard['production_config_sha256'] == digest(SGLANG_CONFIG), 'production guard binding changed')
    if current.get('rehearsal'):
        picker_pointer(root)
        require(guard['baseline'] == load(root / 'production-resource-baseline.json'), 'absolute resource baseline changed')
    baseline = guard['baseline']
    prior = guard.get('last_observation')
    clients = [current['owner'], current['supervisor']]
    if current.get('resource_sampler'):
        clients.append(current['resource_sampler'])
    participating = telemetry_units(current)
    sample = handoff.collect(sys.modules[__name__], clients=clients, units=participating, previous=prior)
    sample.update(campaign_id=current['campaign_id'], unit=SGLANG_UNIT,
                  swap_in_pages=sample['pswpin'] - baseline['pswpin'],
                  swap_out_pages=sample['pswpout'] - baseline['pswpout'],
                  swap_policy=picker_paging.POLICY_ID)
    failures = handoff.violations(sample, baseline, warmed=False)
    try:
        sample['watcher'] = picker_paging.require_fresh(root.parent)
    except RuntimeError:
        failures.append('watcher_evidence_failed')
    if guard.get('native_logs'):
        sample['native_logs'] = handoff.native_windows(sys.modules[__name__], guard['native_logs'])
        guard['native_logs'] = sample['native_logs']
        if any(v['fatal_or_recovery'] for v in sample['native_logs'].values()):
            failures.append('native_recovery_or_allocation_failure')
    info = sample['units'][SGLANG_UNIT]
    transition = state(root).get('transition')
    intentional = bool(transition and transition.get('boot_id') == boot_id() and
                       transition.get('until_monotonic', 0) >= time.monotonic())
    group = info.get('ControlGroup')
    invocation = info.get('InvocationID')
    sample.update(invocation_id=invocation, active_state=info.get('ActiveState'), intentional_transition=intentional)
    sample['unit_result'] = info.get('Result')
    if info.get('Result') == 'oom-kill':
        failures.append('production_unit_oom_kill')
    ready_path = root / 'production-ready-invocation.json'
    readiness = load(ready_path) if ready_path.exists() else {}
    warmed = bool(readiness.get('campaign_id') == current['campaign_id'] and
                  readiness.get('invocation_id') == invocation and readiness.get('passed') is True and
                  info.get('ActiveState') == 'active')
    sample['warmed'] = warmed
    if current.get('expected_engine') == 'strata':
        native = sample['units'][FALLBACK_UNIT]
        path = root / 'q2-ready.json'
        proof = load(path) if path.is_file() else {}
        native_warm = bool(native.get('ActiveState') == 'active' and proof.get('passed') and
                           proof.get('invocation') == native.get('InvocationID'))
        sample['q2_warmed'] = native_warm
        if native_warm:
            if sample['gpu_free_mib'] < 512:
                failures.append('q2_gpu_headroom')
            if not sample['gpu_pids'] or not sample['listeners'].get('8080') or any(
                    sample['processes'].get(str(pid), {}).get('group') != native.get('ControlGroup')
                    for pid in set(sample['gpu_pids']).union(*sample['listeners'].values())):
                failures.append('q2_gpu_or_listener_ownership')
        elif not intentional:
            failures.append('q2_readiness_lost')
    if warmed and intentional and invocation != transition.get('outgoing_invocation') and transition.get('kind') in ('promotion', 'quality-start', 'quality-restart'):
        with locked(root):
            latest = state(root)
            if latest['mode'] == 'armed' and latest.get('transition') == transition:
                update(root, transition=None, production_invocation=invocation)
        # Successful readiness ends the start grace window, including after UI restart.
        intentional = False
        sample['intentional_transition'] = False
    if group:
        group_path = Path('/sys/fs/cgroup') / group.lstrip('/')
        require(group_path.resolve().is_relative_to('/sys/fs/cgroup'), 'invalid production cgroup path')
        events_path = group_path / 'memory.events'
        try:
            sample['memory.events'] = events_path.read_text()
            events = dict(line.split() for line in sample['memory.events'].splitlines())
            if any(int(events.get(key, 0)) for key in ('oom', 'oom_kill', 'oom_group_kill')):
                failures.append('production_cgroup_oom')
            sample['memory.current'] = (group_path / 'memory.current').read_text().strip()
        except FileNotFoundError:
            if not intentional:
                failures.append('production_cgroup_evidence_missing')
    elif warmed and not intentional:
        failures.append('production_cgroup_missing')
    if warmed and not intentional:
        if sample['gpu_free_mib'] < 512:
            failures.append('gpu_headroom')
        processes = gpu_processes()
        members = cgroup_members(group)
        sample['gpu_processes'] = processes
        sample['cgroup_members'] = members
        if not processes or any(process['pid'] not in members for process in processes):
            failures.append('production_gpu_ownership')
    elif not warmed and not intentional and current.get('expected_engine', 'sglang') == 'sglang':
        failures.append('production_readiness_lost')
    production_log_window(guard, sample, failures)
    if current.get('rehearsal') and not (
            guard['last_sample_monotonic'] <= sample['monotonic'] <= time.monotonic() < guard['last_sample_monotonic'] + 3):
        failures.append('independent_sampler_gap')
    persist_guard_row(root, guard, sample, failures)
    if failures:
        raise ResourceFailure('independent production guard failed')
    return sample


def production_log_window(guard, sample, failures):
    with PRODUCTION_LOG.open('rb') as stream:
        info = os.fstat(stream.fileno())
        start = guard['log_line_start']
        require((info.st_dev, info.st_ino) == (guard['log_device'], guard['log_inode']) and
                0 <= start <= guard['log_offset'] <= info.st_size, 'owned production log rotated or truncated')
        stream.seek(start)
        chunk = stream.read()
        next_offset = stream.tell()
    text = chunk.decode('utf-8', errors='replace')
    if FATAL.search(text):
        failures.append('fatal_allocation')
    if PRODUCTION_RECOVERY.search(text):
        failures.append('engine_recovery_or_nonfinite')
    sample['log_window'] = {'path': str(PRODUCTION_LOG), 'start': guard['log_offset'], 'end': next_offset,
                            'sha256': hashlib.sha256(memoryview(chunk)[guard['log_offset'] - start:]).hexdigest()}
    # Re-read a split line from its original private log, never copy its payload
    # (which can include request data) into the guard cursor or diagnostics.
    guard.update(log_offset=next_offset, log_line_start=start + chunk.rfind(b'\n') + 1)


def persist_guard_row(root, guard, sample, failures):
    sample['failures'] = failures
    append(root / 'production-resources.jsonl', sample)
    if failures:
        production_guard_failure(root, failures, sample)
    guard.update(last_observation=handoff.observation_state(sample), last_sample_monotonic=sample['monotonic'])
    save(root / 'production-guard.json', guard)


def guard_required(root, current):
    return bool(current.get('production_guard_required') or (root / 'production-guard.json').is_file())


def restoration_sample_locked(root, current, *, warmed=False):
    """Use the original cursor and baseline, never the restored config/pointer."""
    try:
        guard = load(root / 'production-guard.json')
        base = guard['baseline']
        require(guard['campaign_id'] == current['campaign_id'] and guard['boot_id'] == boot_id() and
                base == load(root / 'production-resource-baseline.json'), 'restoration guard binding lost')
        # Retain evidence for living clients, never bind a reused PID on behalf
        # of the dead owner/supervisor. Engine/listener checks remain strict.
        clients = [current[key] for key in ('owner', 'supervisor', 'resource_sampler', 'restorer') if alive(current.get(key))]
        units = telemetry_units(current)
        row = handoff.collect(sys.modules[__name__], previous=guard.get('last_observation'), clients=clients, units=units)
        warmed = warmed or bool(current.get('restore_warmed_invocation'))
        errors = handoff.violations(row, base, warmed=warmed)
        try:
            row['watcher'] = picker_paging.require_fresh(root.parent, restoring=True)
            if row['watcher']['failed']:
                errors.append('watcher_failed_before_or_during_restore')
        except Exception:
            errors.append('restore_watcher_evidence_lost')
        phase = 'restoration' if current['mode'] == 'restoring' else 'awaiting_restoration'
        row.update(phase=phase, campaign_id=current['campaign_id'], warmed=warmed,
                   swap_in_pages=row['pswpin'] - base['pswpin'], swap_out_pages=row['pswpout'] - base['pswpout'])
        if current.get('restore_warmed_invocation'):
            native = row['units'][FALLBACK_UNIT]
            if native.get('ActiveState') != 'active' or native.get('InvocationID') != current['restore_warmed_invocation']:
                errors.append('restored_q2_generation_changed')
        # Keep real host and worker rows even if a log window is missing.
        try:
            production_log_window(guard, row, errors)
            if guard.get('native_logs'):
                row['native_logs'] = handoff.native_windows(sys.modules[__name__], guard['native_logs'])
                guard['native_logs'] = row['native_logs']
                if any(v['fatal_or_recovery'] for v in row['native_logs'].values()):
                    errors.append('native_recovery_or_allocation_failure')
        except Exception as exc:
            guard_exception(root, exc, 'restore_log_evidence_missing')
            errors.append('restore_log_evidence_missing')
        if not (guard['last_sample_monotonic'] <= row['monotonic'] <= time.monotonic() < guard['last_sample_monotonic'] + 3):
            errors.append('restore_sampler_gap')
        persist_guard_row(root, guard, row, errors)
    except Exception as exc:
        guard_exception(root, exc, 'restore_evidence_missing')


def resource_sampler(root):
    """The single read-only transient unit outlives the owner and supervisor.

    Never restore from the sampling loop, take the engine lease or restart this
    unit. The supervisor/watchdog own emergency actions, including long waits.
    """
    me = identity(os.getpid())
    with locked(root):
        current = state(root)
        record = current['units'].get(os.environ.get('QUALITY_OPERATION_UNIT'), {})
        require(current['mode'] == 'armed' and not current.get('resource_sampler') and
                record.get('kind') == 'sampler' and record.get('invocation_id') and
                record['invocation_id'] == os.environ.get('INVOCATION_ID') and
                record['control_group'] == handoff.procgroup(Path('/proc/self')), 'unregistered resource sampler')
        update(root, resource_sampler=me)
    while True:
        tick = time.monotonic()
        current = state(root)
        if current['mode'] in TERMINAL:
            return
        if current['mode'] == 'restoring' and guard_required(root, current):
            with production_guard_lock(root):
                current = state(root)
                if current['mode'] == 'restoring':
                    restoration_sample_locked(root, current)
        elif current.get('production_expected'):
            if alive(current.get('owner')) and alive(current.get('supervisor')):
                try:
                    production_guard_sample(root)
                except ResourceFailure:
                    pass  # Durable first failure triggers restore; keep observing.
            else:
                # The watchdog may take a timer tick to discover a dead
                # supervisor. Fail now; continue measuring across the takeover.
                with production_guard_lock(root):
                    current = state(root)
                    if current['mode'] not in TERMINAL:
                        production_guard_failure(root, ['guard_control_identity_lost'])
                        restoration_sample_locked(root, current)
        time.sleep(max(0, tick + 1 - time.monotonic()))


def restoration_backup(root, stop):
    """Only sample if the registered single-shot unit is dead, never relaunch it."""
    while not stop.is_set():
        tick = time.monotonic()
        current = state(root)
        if current['mode'] != 'restoring':
            return
        if not alive(current.get('resource_sampler')):
            with production_guard_lock(root):
                current = state(root)
                if current['mode'] != 'restoring':
                    return
                production_guard_failure(root, ['resource_sampler_identity_lost'])
                restoration_sample_locked(root, current)
        stop.wait(max(0, tick + 1 - time.monotonic()))


def supervise(root, owner_pid):
    owner = identity(owner_pid)
    me = identity(os.getpid())
    require(owner != me, 'supervisor must be independent from its owner')
    with locked(root):
        current = armed(root, lifecycle=False)
        require(not alive(current.get('supervisor') or {}), 'a live supervisor already owns this campaign')
        update(root, owner=owner, supervisor=me)
        save(root / 'heartbeat.json', {'campaign_id': current['campaign_id'], 'boot_id': boot_id(), 'monotonic': time.monotonic(), 'at': now()})
    install_watchdog(root)
    guarded_engine = current.get('production', {}).get('engine') == 'sglang'
    if guarded_engine:
        register_start(root, 'sampler', ['/usr/bin/python3', '-B', root / 'controller.py',
                                        'resource-sampler', '--run-root', root],
                       log_path=root / 'operations' / 'resource-sampler.log', lifecycle=False)
    stopping = threading.Event()
    def interrupted(signum, frame):
        stopping.set()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    next_heartbeat = 0.0
    registration_deadline = time.monotonic() + 15
    while True:
        tick = time.monotonic()
        current = state(root)
        if current['mode'] in TERMINAL:
            return
        if stopping.is_set() or not alive(owner):
            if guard_required(root, current):
                production_guard_failure(root, ['supervisor_termination_or_owner_loss'])
            restore(root, reason='supervisor termination or lost owner')
            return
        if current['mode'] == 'armed':
            if tick >= next_heartbeat:
                save(root / 'heartbeat.json', {'campaign_id': current['campaign_id'], 'boot_id': boot_id(), 'monotonic': tick, 'at': now()})
                next_heartbeat = tick + 10
            if guarded_engine:
                if not alive(current.get('resource_sampler')):
                    if current.get('resource_sampler') or current.get('production_expected') or tick >= registration_deadline:
                        production_guard_failure(root, ['resource_sampler_identity_lost'])
                elif current.get('production_expected'):
                    try:
                        stamp = load(root / 'production-guard.json')['last_sample_monotonic']
                        if not 0 <= time.monotonic() - stamp < 3:
                            production_guard_failure(root, ['production_resource_sampler_stalled'])
                    except Exception as exc:
                        guard_exception(root, exc, 'guard_cursor_missing')
                if (root / 'production-guard-failure.json').is_file():
                    restore(root, reason='independent production resource/log guard failed')
                    return
        elif current['mode'] == 'restoring' and not alive(current.get('restorer')):
            if guard_required(root, current):
                production_guard_failure(root, ['restorer_identity_lost'])
            restore(root, reason='resuming interrupted restoration')
            return
        stopping.wait(max(0, 1 - (time.monotonic() - tick)))


def watchdog(root):
    current = state(root)
    if current['mode'] in TERMINAL:
        disarm(root)
        return
    if current['mode'] == 'restoring':
        if not alive(current.get('restorer') or {}):
            if guard_required(root, current):
                production_guard_failure(root, ['restorer_identity_lost'])
            restore(root, reason='resuming interrupted restoration')
        return
    reason = None
    try:
        heartbeat = load(root / 'heartbeat.json')
        if current['boot_id'] != boot_id() or not alive(current.get('owner') or {}) or not alive(current.get('supervisor') or {}):
            reason = 'campaign process identity lost'
        elif heartbeat['campaign_id'] != current['campaign_id'] or heartbeat['boot_id'] != boot_id() or not 0 <= time.monotonic() - heartbeat['monotonic'] <= 120:
            reason = 'campaign heartbeat lost'
        if current.get('production_expected'):
            transition = current.get('transition')
            intentional = transition and transition.get('boot_id') == boot_id() and transition.get('until_monotonic', 0) >= time.monotonic()
            if production_descriptor(root)['engine'] == 'sglang':
                guard = load(root / 'production-guard.json')
                if not alive(current.get('resource_sampler')) or not 0 <= time.monotonic() - guard['last_sample_monotonic'] < 3:
                    production_guard_failure(root, ['production_resource_sampler_stalled'])
                    reason = 'independent production resource sampler stalled'
            selected_unit = {'strata': FALLBACK_UNIT, 'infer': INFER_UNIT}.get(current.get('expected_engine'), production_descriptor(root)['unit'])
            quality = unit_info(selected_unit)
            if not intentional and (quality.get('ActiveState') != 'active' or
                                    quality.get('InvocationID') != current.get('production_invocation')):
                reason = 'unexpected selected-service termination or restart'
            elif intentional and quality.get('ActiveState') == 'active':
                with locked(root):
                    if state(root)['mode'] == 'armed':
                        update(root, production_invocation=quality.get('InvocationID'))
    except (Blocked, OSError, KeyError, ValueError):
        reason = 'invalid or missing campaign heartbeat'
    if reason:
        if guard_required(root, current):
            production_guard_failure(root, ['watchdog_emergency_restoration'])
        restore(root, reason=reason)


def api(config, path, payload=None, timeout=30, *, port=None):
    host_port = int(port if port is not None else config.get('port', 8080))
    require(host_port in (8080, 18080), 'unexpected inference port')
    key = config.get('api_key')
    require(isinstance(key, str) and key, 'authenticated API key is missing')
    data = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    request = urllib.request.Request(f'http://127.0.0.1:{host_port}' + path, data=data,
                                    headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout) as response:
        return parse_json(response.read().decode())


def ready(config, *, timeout=600, guard=None):
    expected = config['model_name']
    deadline = time.monotonic() + timeout
    last = 'not ready'
    while time.monotonic() < deadline:
        if guard:
            guard.check()
        try:
            health = api(config, '/health', timeout=5)
            models = api(config, '/v1/models', timeout=5)
            require(health.get('status') == 'ok' and health.get('loaded') is True, 'engine not loaded')
            require(health.get('model') == expected and health.get('max_context') == 131072, 'health identity/context mismatch')
            matches = [item for item in models.get('data', []) if item.get('id') == expected]
            require(len(matches) == 1, 'selected model missing from authenticated models')
            item = matches[0]
            context = (item.get('meta') or {}).get('n_ctx')
            require(context == 131072, 'authenticated models context mismatch')
            return {'health': health, 'models': models, 'at': now()}
        except (OSError, ValueError, urllib.error.HTTPError, Blocked) as exc:
            last = str(exc)
            time.sleep(1)
    raise Blocked('startup deadline: ' + last)


def algebra(config):
    answer = api(config, '/v1/chat/completions', {'model': config['model_name'], 'messages': [
        {'role': 'user', 'content': 'Solve 7*x + 5 = 54. Return only the integer value of x, with no explanation.'}],
        'temperature': 0, 'max_tokens': 64, 'stream': False, 'chat_template_kwargs': {'enable_thinking': False}}, timeout=600)
    require(answer.get('choices', [{}])[0].get('message', {}).get('content', '').strip() == '7', 'fallback algebra proof failed')
    return answer


def port_open(port):
    with socket.socket() as sock:
        sock.settimeout(0.2)
        return sock.connect_ex(('127.0.0.1', port)) == 0


def gpu_processes():
    result = command(['nvidia-smi', '--query-compute-apps=pid,process_name,used_gpu_memory', '--format=csv,noheader,nounits'], timeout=10)
    records = []
    for line in result.stdout.splitlines():
        fields = [item.strip() for item in line.split(',')]
        require(len(fields) == 3 and fields[0].isdigit(), 'unrecognized GPU process inventory')
        records.append({'pid': int(fields[0]), 'name': fields[1], 'used_mib': fields[2]})
    return records


def released(*ports, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not any(port_open(port) for port in ports) and not gpu_processes():
            return
        time.sleep(1)
    raise Blocked('port or GPU remains owned; no arbitrary listener/process will be killed')


def snapshot_entry(root, path):
    matches = [item for item in load(root / 'snapshot.json')['files'] if item['path'] == str(path)]
    require(len(matches) == 1, 'missing original safety input')
    return matches[0]


def saved_config(root):
    entry = snapshot_entry(root, FALLBACK_CONFIG)
    require(entry['exists'] and digest(entry['saved_path']) == entry['sha256'], 'fallback snapshot unavailable')
    config = load(entry['saved_path'])
    require(flag_value(config['args'], '--max-context') == '131072' and flag_value(config['args'], '--vram-reserve-mib') == '1280', 'snapshot is not reserve1280 fallback')
    return config


def restore_files(root):
    for entry in load(root / 'snapshot.json')['files']:
        path = Path(entry['path'])
        if entry['exists']:
            require(digest(entry['saved_path']) == entry['sha256'], 'original artifact corrupted')
            atomic(path, Path(entry['saved_path']).read_bytes(), entry.get('mode') or 0o600)
        else:
            require(not path.exists() or path.is_file(), 'refusing to remove non-file integration path')
            path.unlink(missing_ok=True)


def restore_enablement(root):
    for unit, record in load(root / 'snapshot.json')['units'].items():
        value = record['is-enabled']
        if value == 'enabled':
            systemctl('unmask', unit)
            systemctl('enable', unit)
        elif value == 'enabled-runtime':
            systemctl('unmask', unit)
            systemctl('enable', '--runtime', unit)
        elif value in ('masked', 'masked-runtime'):
            systemctl('mask', *(['--runtime'] if value == 'masked-runtime' else []), unit)
        elif value in ('disabled', 'not-found', ''):
            if unit_info(unit).get('LoadState') != 'not-found':
                systemctl('disable', unit)
        else:
            require(value in ('static', 'indirect', 'generated', 'alias'), 'unsupported original enablement state')


def clear_absent_stock_failure(root):
    unit = SGLANG_UNIT
    if state(root)['mode'] != 'restoring' or unit_info(unit).get('ActiveState') != 'failed':
        return
    path = UNITS / unit
    record = load(root / 'snapshot.json')['units'][unit]
    info = unit_info(unit)
    require(record['is-active'] == 'inactive' and not snapshot_entry(root, path)['exists']
            and not os.path.lexists(path) and info.get('LoadState') == 'not-found'
            and info.get('MainPID') == '0' and 'ControlGroup' in info and not cgroup_members(info['ControlGroup']),
            'failed stock unit is not absent and drained')
    inventory = handoff.collect(sys.modules[__name__])
    require(all(p['status'] == 'live' and p['worker'] and p['worker']['unit'] != unit
                for p in inventory['processes'].values()), 'stock workers not proved absent')
    systemctl('reset-failed', unit)


def original_state(root):
    doc = load(root / 'snapshot.json')
    bad = []
    for entry in doc['files']:
        path = Path(entry['path'])
        if path.is_symlink() or (path.exists() != entry['exists']) or (entry['exists'] and
                (digest(path) != entry['sha256'] or stat.S_IMODE(path.stat().st_mode) != entry['mode'])):
            bad.append(str(path))
    for unit, original in doc['units'].items():
        if any(systemctl(op, unit, check=False).stdout.strip() != expected for op, expected in original.items()):
            bad.append(unit)
    require(not bad, 'snapshot restoration differs: ' + ','.join(bad))
    return {'restored_files': len(doc['files']), 'restored_unit_states': doc['units']}


def finish_restoration(root, proof):
    # The terminal decision and final warmed row share the sampler lock:
    # neither an in-flight sample nor an unreported exception may pass it.
    with production_guard_lock(root):
        current = state(root)
        if guard_required(root, current):
            for role in ('owner', 'supervisor', 'resource_sampler'):
                if not alive(current.get(role)):
                    production_guard_failure(root, [role + '_identity_lost'])
            restoration_sample_locked(root, current, warmed=True)
            try:
                stamp = load(root / 'production-guard.json')['last_sample_monotonic']
                if not 0 <= time.monotonic() - stamp < 3:
                    production_guard_failure(root, ['restore_sampler_gap'])
            except Exception as exc:
                guard_exception(root, exc, 'restore_final_cursor_missing')
            # passed describes verified rollback, NOT admission/retention.
            proof['production_guard_passed'] = not (root / 'production-guard-failure.json').exists()
        save(root / 'restore-proof.json', proof)
        with locked(root):
            update(root, mode='restored', restored_at=now())
    disarm(root)
    return proof


def restore(root, *, reason='explicit terminal restoration'):
    me = identity(os.getpid())
    with locked(root):
        current = state(root)
        if current['mode'] == 'restored':
            return load(root / 'restore-proof.json')
        require(current['mode'] != 'committed', 'committed campaign cannot be silently rolled back; explicitly select Q2')
        if current['mode'] == 'restoring' and alive(current.get('restorer')):
            return {'mode': 'restoring', 'owner': current['restorer']}
        guarded = guard_required(root, current)
        interrupted = current['mode'] == 'restoring'
        update(root, mode='restoring', restorer=me, restore_reason=reason, production_expected=False,
               production_guard_required=guarded, restore_warmed_invocation=None)
    if interrupted and guarded:
        production_guard_failure(root, ['restorer_identity_lost'])
    stop = threading.Event()
    try:
        if guarded:
            # No sampling rendezvous before emergency stops. This thread only
            # takes over a *dead* sampler; the ordinary observer is independent.
            try:
                threading.Thread(target=restoration_backup, args=(root, stop), daemon=True,
                                 name='emergency-resource-backup').start()
            except RuntimeError as exc:
                guard_exception(root, exc, 'restoration_backup_unavailable')
        if current.get('rehearsal_snapshot') and not current.get('production_interrupted'):
            # Admission/installation can fail with another user's Q2 request
            # arriving. Never stop a fallback we did not interrupt.
            if current.get('installation_started'):
                stop_owned(root)
                with production_lease():
                    restore_files(root)
                    systemctl('daemon-reload')
                    clear_absent_stock_failure(root)
                    if load(root / 'snapshot.json')['units'][ROUTER_UNIT]['is-active'] == 'active':
                        systemctl('restart', ROUTER_UNIT)
            ready(saved_config(root), timeout=15)
            proof = {'passed': True, 'unchanged': original_state(root), 'no_engine_interrupted': True}
            return finish_restoration(root, proof)
        stop_owned(root)
        # Terminal restoration must cancel offending inference before waiting for
        # shared router response leases. Never replay the interrupted request.
        for selected_unit in (QUALITY_UNIT, SGLANG_UNIT):
            if unit_info(selected_unit).get('LoadState') != 'not-found':
                systemctl('stop', selected_unit)
        if unit_info(INFER_UNIT).get('ActiveState') in ('active', 'activating', 'reloading'):
            systemctl('stop', INFER_UNIT)
        systemctl('stop', FALLBACK_UNIT)
        with production_lease():
            released(8080, 18080)
            restore_files(root)
            systemctl('daemon-reload')
            clear_absent_stock_failure(root)
            restore_enablement(root)
            systemctl('start', FALLBACK_UNIT, timeout=660)
            config = saved_config(root)
            proof = {'passed': True, 'campaign_id': state(root)['campaign_id'], 'at': now(),
                     'q2': handoff.q2_ready(sys.modules[__name__], config)}
            if guarded:
                with locked(root):
                    update(root, restore_warmed_invocation=proof['q2']['invocation'])
            # The launcher's last-used timestamps/state writes are not original inputs.
            restore_files(root)
            router = load(root / 'snapshot.json')['units'].get(ROUTER_UNIT, {})
            if router.get('is-active') == 'active':
                systemctl('restart', ROUTER_UNIT)
            elif router.get('is-active') == 'inactive':
                systemctl('stop', ROUTER_UNIT)
            proof.update(original_state(root))
            return finish_restoration(root, proof)
    except BaseException as exc:
        save(root / 'restore-error.json', {'at': now(), 'diagnostic': guard_diagnostic(exc, 'restore'), 'mode': 'restoring'})
        if guarded and isinstance(exc, Exception):
            raise Blocked('restoration incomplete; see private restore-error.json diagnostic') from None
        raise
    finally:
        stop.set()


@leased_production
def recover_row(root):
    armed(root)
    # Recovery is not terminal and does not replace any integration originals.
    stop_owned(root, exclude=(os.environ.get('QUALITY_OPERATION_UNIT', ''),))
    for selected_unit in (QUALITY_UNIT, SGLANG_UNIT):
        if unit_info(selected_unit).get('LoadState') != 'not-found':
            systemctl('stop', selected_unit)
    systemctl('stop', FALLBACK_UNIT)
    released(8080, 18080)
    for path in (FALLBACK_PRESET, FALLBACK_CONFIG, CONFIG / 'profiles/launch-qwen3-8-flash-q2_0-128k.json', STATE / 'launch/qwen3-8-flash-q2_0-128k.tune.json'):
        entry = snapshot_entry(root, path)
        require(entry['exists'] and digest(entry['saved_path']) == entry['sha256'], 'fallback input missing or modified')
        atomic(path, Path(entry['saved_path']).read_bytes(), entry.get('mode') or 0o600)
    systemctl('start', FALLBACK_UNIT, timeout=660)
    config = saved_config(root)
    proof = {'passed': True, 'at': now(), 'mode': 'armed', 'ready': ready(config), 'answer': algebra(config)}
    append(root / 'recoveries.jsonl', proof)
    for path in (FALLBACK_PRESET, FALLBACK_CONFIG, CONFIG / 'profiles/launch-qwen3-8-flash-q2_0-128k.json', STATE / 'launch/qwen3-8-flash-q2_0-128k.tune.json'):
        entry = snapshot_entry(root, path)
        atomic(path, Path(entry['saved_path']).read_bytes(), entry.get('mode') or 0o600)
    with locked(root):
        armed(root)
        update(root, production_interrupted=False)
    return proof


def flag_value(args, name):
    matches = []
    for index, item in enumerate(args):
        if item == name:
            require(index + 1 < len(args) and not args[index + 1].startswith('--'), f'missing value for {name}')
            matches.append(args[index + 1])
        elif item.startswith(name + '='):
            matches.append(item[len(name) + 1:])
    require(len(matches) <= 1, f'duplicate flag {name}')
    return matches[0] if matches else None


def remove_flag(args, name, *, valued=True):
    result = []
    index = 0
    while index < len(args):
        value = args[index]
        if value == name:
            index += 2 if valued else 1
        elif value.startswith(name + '='):
            index += 1
        else:
            result.append(value)
            index += 1
    return result


def put_flag(args, name, value=None):
    args = remove_flag(args, name, valued=value is not None)
    return args + [name] + ([] if value is None else [str(value)])


def topology():
    result = {'allowed': sorted(os.sched_getaffinity(0)), 'core': None, 'atom': None, 'cpus': {}}
    for kind in ('core', 'atom'):
        path = Path('/sys/devices') / ('cpu_' + kind) / 'cpus'
        if path.exists():
            result[kind] = path.read_text().strip()
    for cpu in result['allowed']:
        base = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        result['cpus'][str(cpu)] = {name: (base / name).read_text().strip() for name in ('physical_package_id', 'core_id', 'thread_siblings_list')}
    return result


def engine_inventory(root):
    data = catalog(root)
    engine_dir = Path(data['engine_dir']).expanduser()
    metadata = load(engine_dir / 'engine-component.json')
    require(metadata.get('version') == '0.1.45.3', 'engine version changed; upgrades are not authorized')
    binary = engine_dir / 'strata'
    expected = next(item for item in metadata['files'] if item['path'] == 'strata')
    require(digest(binary) == expected['sha256'], 'installed engine hash mismatch')
    env = dict(os.environ, LD_LIBRARY_PATH=str(engine_dir), PYTHONNOUSERSITE='1')
    help_result = command([binary, '--help'], timeout=60, check=False, env=env)
    require(help_result.returncode in (0, 1) and '--max-context' in help_result.stdout + help_result.stderr, 'native help unavailable')
    families = command([binary, '--families'], timeout=60, env=env).stdout
    record = {'at': now(), 'binary': str(binary), 'sha256': expected['sha256'], 'component': metadata,
              'bundle': str(BUNDLE), 'setup_sha256': digest(BUNDLE / 'setup.py'), 'families': families,
              'cli_version': command([HOME / '.local/bin/strata', '--version'], timeout=60).stdout.strip(),
              'server_sha256': digest(BUNDLE / 'serve/server.py'),
              'help': help_result.stdout + help_result.stderr, 'topology': topology()}
    save(root / 'engine-inventory.json', record)
    return record


def validate_candidate_config(row, config):
    require(config.get('model_name') == row['model_id'], 'installed model identity mismatch')
    require(isinstance(config.get('args'), list) and all(isinstance(v, str) for v in config['args']), 'invalid native arguments')
    require(flag_value(config['args'], '--max-context') == '131072', 'candidate must use 131072 context')
    require(Path(config['tokenizer']).is_dir(), 'model-specific tokenizer missing')
    for option in ('--native', '--pack', '--ple-gguf', '--expert-profile'):
        value = flag_value(config['args'], option)
        if value is not None:
            require(Path(value).exists(), 'candidate model/preparation artifact missing: ' + option)
    if row['family'] == 'qwen36':
        require(config.get('arch') == 'qwen35moe' and flag_value(config['args'], '--mtp') == '2', 'native qwen36 architecture/MTP mismatch')
        require(flag_value(config['args'], '--expert-vram') is not None, 'native expert VRAM allocation missing')
        require(not any(option in config['args'] for option in ('--kv', '--pack', '--resident-experts', '--mmap-experts', '--kv-resident', '--pcie-frac', '--vram-reserve-mib')), 'Flash flags must not be transferred to qwen36')
    else:
        require(flag_value(config['args'], '--kv') == 'int8', 'Flash KV format mismatch')
        require(flag_value(config['args'], '--expert-profile') is not None and flag_value(config['args'], '--mtp') is not None, 'Flash family profile/MTP missing')
        if row['family'] == 'coder':
            require('coder' in str(flag_value(config['args'], '--expert-profile')) and 'coder' in config['tokenizer'], 'coder profile/tokenizer were substituted')


def prepare(root, name):
    armed(root)
    row = candidate(root, name)
    inventory = engine_inventory(root)
    setup_text = (BUNDLE / 'setup.py').read_text()
    require(row['revision'] in setup_text and row['repository'] in setup_text, 'installed catalog pin changed')
    if row.get('arch'):
        require(row['arch'] in inventory['families'], 'actual installed engine does not advertise qwen35moe')
    for artifact in row.get('artifacts', []):
        if artifact.get('sha256'):
            require(artifact['sha256'] in setup_text and str(artifact['bytes']) in setup_text.replace('_', ''), 'installer artifact identity does not match frozen pin')
    folder = root / 'prepare' / name
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    try:
        if row['install_argv'] is not None:
            data_dir = str(shared_data_dir())
            catalog_data = catalog(root)['data_dir'].replace('${INFER_DATA_DIR}', data_dir)
            require(shutil.disk_usage(Path(catalog_data).expanduser()).free >= row['min_free_bytes'], 'insufficient model-volume space; partial files retained')
            require('if CONTROL:' in setup_text and 'never fetched or built' in setup_text, 'installer engine-reuse contract unavailable')
            env = {'STRATA_CONTROL_INSTALL': '1', 'STRATA_INSTALL_DIR': str(Path(catalog(root)['install_dir']).expanduser()),
                   'PYTHONNOUSERSITE': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PATH': '/usr/bin:/bin', 'HOME': str(HOME)}
            unit = register_start(root, 'install', [BUNDLE / 'python/bin/python3', BUNDLE / 'setup.py',
                                                   *(os.path.expanduser(arg.replace('${INFER_DATA_DIR}', data_dir))
                                                     for arg in row['install_argv'])],
                                  log_path=folder / 'installer.log', env=env)
            try:
                wait_unit(root, unit)
            finally:
                stop_unit(root, unit)
            require(digest(inventory['binary']) == inventory['sha256'], 'installer replaced engine; candidate unavailable')
        config = load(Path(row['config_path']).expanduser())
        validate_candidate_config(row, config)
        files = []
        for option in ('--native', '--ple-gguf', '--expert-profile', '--pack', '--mtp'):
            value = flag_value(config['args'], option)
            if value and Path(value).exists():
                path = Path(value)
                files.append({'role': option, 'path': str(path), 'bytes': path.stat().st_size if path.is_file() else None})
        # Installer owns verification/resume; never create completion markers here.
        proof = {'passed': True, 'candidate_id': name, 'revision': row['revision'], 'at': now(),
                 'config_path': row['config_path'], 'config_sha256': digest(Path(row['config_path']).expanduser()), 'artifacts': files,
                 'engine_sha256': inventory['sha256'], 'setup_sha256': inventory['setup_sha256']}
        save(folder / 'result.json', proof)
        return proof
    except BaseException as exc:
        save(folder / 'result.json', {'passed': False, 'candidate_id': name, 'at': now(), 'error': str(exc), 'partial_files_retained': True})
        raise


def row_results(root, name):
    folder = root / 'rows' / name
    return [load(path) for path in sorted(folder.glob('*/result.json'))] if folder.exists() else []


def best_stage(root, name, names):
    rows = [row for row in row_results(root, name) if row.get('row_id') in names and row.get('screen_passed') is True
            and isinstance(row.get('decode_tok_s'), (int, float)) and row['decode_tok_s'] > 0
            and set(row.get('cold_prefill_ms', {})) == {'8192', '65536'}]
    require(rows, 'matrix prerequisite stage has no eligible completed row')
    baseline = [row for row in row_results(root, name) if row.get('row_id') in ('K0', 'N13')
                and row.get('phase') == 'qualify' and set(row.get('cold_prefill_ms', {})) == {'8192', '65536'}]
    require(baseline, 'missing initial baseline prefill evidence')
    reference = baseline[0]['cold_prefill_ms']
    rows = [row for row in rows if all(row.get('cold_prefill_ms', {}).get(size, math.inf) <= 1.2 * value for size, value in reference.items())]
    require(rows, 'matrix placement exceeds cold-prefill bound')
    return max(rows, key=lambda row: row['decode_tok_s'])


def matrix_controls(root, row, row_id):
    native = row['family'] == 'qwen36'
    matrix = catalog(root)['native_matrix' if native else 'flash_matrix']
    require(row_id in matrix, 'unknown or family-incompatible matrix row')
    controls = {'pool_workers': 13} if native else {'pool_workers': 13, 'pool_affinity': 'all', 'host_core': 'first',
                                                              'kv_resident': None, 'pcie_frac': None, 'vram_reserve_mib': 1280}
    baseline_id = 'N13' if native else 'K0'
    initial = [item for item in row_results(root, row['id']) if item.get('row_id') == baseline_id and item.get('passed')]
    if initial:
        controls.update(initial[0]['controls'])
    if not native and row_id in ('W12', 'W8', 'W7', 'P7'):
        controls.update(best_stage(root, row['id'], ('K0', 'K1', 'K2'))['controls'])
    elif not native and row_id == 'H':
        controls.update(best_stage(root, row['id'], ('K0', 'K1', 'K2', 'W12', 'W8', 'W7', 'P7'))['controls'])
    elif not native and row_id in ('F0', 'F20', 'F35'):
        controls.update(best_stage(root, row['id'], ('K0', 'K1', 'K2', 'W12', 'W8', 'W7', 'P7', 'H'))['controls'])
    controls.update(matrix[row_id])
    return controls


def private_config(root, row, controls, folder, attempt):
    config = load(Path(row['config_path']).expanduser())
    validate_candidate_config(row, config)
    args = list(config['args'])
    for option in ('--batch', '--slots'):
        args = remove_flag(args, option)
    for option in ('--vision', '--mmap-experts'):
        args = remove_flag(args, option, valued=False)
    for key in ('vision', 'before_load', 'mcp', 'mcp_servers', 'hooks', 'profile', 'preset', 'env'):
        config.pop(key, None)
    bounds = catalog(root)['native_controls' if row['family'] == 'qwen36' else 'flash_controls']
    require(all(key in bounds and value in bounds[key] for key, value in controls.items()), 'matrix controls are outside the frozen family bounds')
    require(attempt in (0, 1, 2), 'headroom adjustment exceeds the fixed retry matrix')
    args = put_flag(args, '--max-context', 131072)
    args = put_flag(args, '--pool-workers', controls['pool_workers'])
    if row['family'] == 'qwen36':
        cap = float(flag_value(args, '--expert-vram')) - attempt
        require(cap > 0, 'native expert VRAM cap exhausted')
        args = put_flag(args, '--expert-vram', f'{cap:.1f}')
    else:
        args = put_flag(args, '--resident-experts')
        for name, value in (('--kv', 'int8'), ('--expert-cache', 'auto'), ('--prefill', 'auto'), ('--spec', 4), ('--spec-min-p', 0.5),
                            ('--pool-affinity', controls['pool_affinity']), ('--host-core', controls['host_core']),
                            ('--vram-reserve-mib', (1280, 1536, 2048)[attempt])):
            args = put_flag(args, name, value)
        for option, value in (('--kv-resident', controls['kv_resident']), ('--pcie-frac', controls['pcie_frac'])):
            args = remove_flag(args, option)
            if value is not None:
                args = put_flag(args, option, value)
    inventory = load(root / 'engine-inventory.json')
    # Installer-owned baseline options are version-bound by prepare and checked
    # at startup. Help omits supported options such as the proven VRAM reserve.
    # Require advertised support for the manual scheduling/placement controls.
    tested_options = ['--pool-workers']
    if row['family'] != 'qwen36':
        tested_options += ['--pool-affinity', '--host-core']
        tested_options += [option for option, key in
                           (('--kv-resident', 'kv_resident'), ('--pcie-frac', 'pcie_frac'))
                           if controls[key] is not None]
    for option in tested_options:
        require(option in inventory['help'], 'native help does not recognize ' + option)
    config.update(args=args, api_key=secrets.token_urlsafe(32), host='127.0.0.1', port=18080, parallel=1,
                  open_browser=False, fit_max_tokens=False, reasoning_close_retry=False, reasoning_loop_recovery=False,
                  reasoning_budget_tokens=0, answer_room=False,
                  log=str(folder / 'engine.log'))
    atomic(folder / 'engine.log', b'')
    save(folder / 'config.json', config)
    return config


def memory_sample():
    memory = {line.split(':', 1)[0]: int(line.split()[1]) * 1024 for line in Path('/proc/meminfo').read_text().splitlines()}
    vm = dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
    end_ns = time.monotonic_ns()
    gpu = command(['nvidia-smi', '--id=0', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], timeout=5)
    return {'at': now(), 'monotonic': end_ns / 1e9, 'end_ns': end_ns, 'gpu_free_mib': int(gpu.stdout.strip()),
            'mem_available_bytes': memory['MemAvailable'], 'pswpin': int(vm['pswpin']), 'pswpout': int(vm['pswpout']),
            'oom_kill': int(vm['oom_kill'])}


class ResourceGuard:
    def __init__(self, root, folder, config):
        self.root, self.folder, self.config = root, folder, config
        self.stop_event = threading.Event()
        self.failure = None
        self.failures = set()
        self.warmed = False
        self.expert = None
        self.expert_base = None
        self.baseline = memory_sample()
        self.samples = []
        self.offsets = {}
        self.partial_lines = {}
        self.worker = None
        self.telemetry_ready = False
        self.request_ids = set()
        self.request_total = 0
        self.expert_count = 0
        self.expert_bytes = 0
        self.mutex = threading.Lock()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def sample(self):
        with self.mutex:
            self._sample()

    def expert_sample(self):
        metrics = api(self.config, '/metrics?requests=all', timeout=5)
        engine = metrics.get('engine', {})
        require(engine.get('model') == self.config['model_name'] and engine.get('max_context') == 131072,
                'expert telemetry engine identity/context mismatch')
        history = metrics.get('requests')
        total = metrics.get('totals', {}).get('requests')
        require(isinstance(history, list) and type(total) is int and total >= self.request_total, 'expert history counter reset or missing')
        fresh = [item for item in history if item.get('id') not in self.request_ids]
        require(len(fresh) == total - self.request_total, 'expert history has a gap or duplicate request IDs')
        for item in reversed(fresh):
            request_id = item.get('id')
            count, mb = item.get('file_blobs'), item.get('file_mb')
            require(isinstance(request_id, str) and request_id and request_id not in self.request_ids,
                    'expert request identity is missing/duplicated')
            require(type(count) is int and count >= 0 and isinstance(mb, (int, float)) and math.isfinite(mb) and mb >= 0,
                    'engine does not report authentic expert-file read fields')
            self.expert_count += count
            self.expert_bytes += int(round(mb * 1000000))
            self.request_ids.add(request_id)
            append(self.folder / 'expert-requests.jsonl', {'at': now(), 'model': self.config['model_name'],
                   'request': item, 'source': 'authenticated /metrics engine DONE file_blobs/file_mb'})
        self.request_total = total
        if self.request_ids:
            self.expert = {'count': self.expert_count, 'bytes': self.expert_bytes, 'verified': True,
                           'source': 'authenticated /metrics engine DONE file_blobs/file_mb',
                           'completed_requests': total}

    def _sample(self):
        sample = memory_sample()
        chunks = []
        for path in (self.folder / 'engine.log', self.folder / 'worker.log'):
            if path.exists():
                with path.open('rb') as stream:
                    offset = self.offsets.get(str(path), 0)
                    require(path.stat().st_size >= offset, 'engine log was truncated')
                    stream.seek(offset)
                    chunk = stream.read()
                    self.offsets[str(path)] = stream.tell()
                text_part = self.partial_lines.get(str(path), '') + chunk.decode('utf-8', errors='replace')
                end = text_part.rfind('\n')
                self.partial_lines[str(path)] = text_part[end + 1:]
                chunks.append(text_part[:end + 1])
        text = '\n'.join(chunks)
        matches = EXPERT.findall(text)
        if matches:
            count, mb = matches[-1]
            sample['engine_expert_totals'] = {'count': int(count), 'bytes': int(round(float(mb) * 1000000))}
        if self.telemetry_ready:
            self.expert_sample()
        sample['expert_reads'] = self.expert or {'count': None, 'bytes': None, 'source': 'unavailable', 'verified': False}
        sample['expert_read_count'] = sample['expert_reads']['count']
        sample['expert_read_bytes'] = sample['expert_reads']['bytes']
        sample['warmed'] = self.warmed
        errors = []
        if sample['mem_available_bytes'] < 8 * GIB:
            errors.append('host_memory')
        if sample['pswpout'] != self.baseline['pswpout']:
            errors.append('swap_out_activity')
        sample['swap_in_pages'] = sample['pswpin'] - self.baseline['pswpin']
        sample['swap_policy'] = 'record_swap_in_reject_swap_out'
        if FATAL.search(text):
            errors.append('fatal_allocation')
        if self.warmed:
            if sample['gpu_free_mib'] < 512:
                errors.append('gpu_headroom')
            if self.expert and self.expert_base and (self.expert['count'] != self.expert_base['count'] or self.expert['bytes'] != self.expert_base['bytes']):
                errors.append('expert_file_reads')
        sample['failures'] = errors
        append(self.folder / 'resources.jsonl', sample)
        self.samples.append(sample)
        if errors:
            self.failures.update(errors)
            self.failure = ','.join(sorted(self.failures))
            if self.worker:
                stop_unit(self.root, self.worker)

    def loop(self):
        try:
            while not self.stop_event.is_set():
                started = time.monotonic()
                self.sample()
                self.stop_event.wait(max(0, 1 - (time.monotonic() - started)))
        except BaseException as exc:
            self.failure = 'resource_monitor_unavailable: ' + str(exc)

    def check(self):
        if self.failure:
            raise ResourceFailure(self.failure)

    def warm(self):
        self.sample()
        self.check()
        require(self.expert is not None, 'expert-file read counters unavailable after warmup; resource guard unverified')
        with self.mutex:
            self.expert_base = dict(self.expert)
            self.warmed = True
        self.sample()
        self.check()

    def finish(self):
        self.stop_event.set()
        self.thread.join(timeout=10)
        require(not self.thread.is_alive(), 'resource sampler did not terminate')
        self.sample()
        self.check()
        require(self.expert_base is not None and self.expert is not None, 'expert-file read counters unavailable: resource guard unverified')
        warmed = [sample for sample in self.samples if sample['warmed']]
        require(warmed, 'no warmed resource samples')
        return {'passed': True, 'min_mem_available_bytes': min(s['mem_available_bytes'] for s in self.samples),
                'min_warmed_gpu_free_mib': min(s['gpu_free_mib'] for s in warmed), 'swap_out_unchanged': True,
                'swap_in_pages': max(s['pswpin'] for s in self.samples) - self.baseline['pswpin'],
                'swap_policy': 'record_swap_in_reject_swap_out',
                'expert_read_bytes_delta': self.expert['bytes'] - self.expert_base['bytes'],
                'expert_read_count_delta': self.expert['count'] - self.expert_base['count'], 'source': self.expert['source']}


def startup_proof(config, folder, row, controls, worker_unit):
    health = ready(config)
    slots = api(config, '/slots')
    require(isinstance(slots, list) and len(slots) == 1 and slots[0].get('n_ctx') == 131072, 'actual slots/context mismatch')
    require(health['health'].get('images') is False, 'vision unexpectedly enabled')
    telemetry = api(config, '/v1/telemetry')
    text = (folder / 'engine.log').read_text(errors='replace') + (folder / 'worker.log').read_text(errors='replace')
    require(not re.search(r'applying (?:saved )?preset|loaded tuning preset|unknown argument|unrecognized (?:option|argument)', text, re.I), 'unexpected preset/unsupported argument')
    if row['family'] == 'qwen36':
        threads = re.findall(r'strata-q36: hybrid experts:.*?on (\d+) CPU threads', text)
        require(threads and int(threads[-1]) == controls['pool_workers'], 'native CPU-thread count not established by engine log')
        affinity = {}
        for pid in cgroup_members(unit_info(worker_unit).get('ControlGroup')):
            executable = Path(f'/proc/{pid}/exe')
            try:
                if executable.resolve().name != 'strata':
                    continue
                for path in sorted(Path(f'/proc/{pid}/task').glob('*/status')):
                    fields = dict(line.split(':', 1) for line in path.read_text().splitlines() if ':' in line)
                    affinity[path.parent.name] = {key: fields[key].strip() for key in ('Name', 'Pid', 'Tgid', 'Cpus_allowed_list')}
            except FileNotFoundError:
                continue
        require(affinity, 'owned native engine affinity snapshot unavailable')
        proof = {'passed': True, 'ready': health, 'slots': slots, 'telemetry': telemetry,
                 'workers': int(threads[-1]), 'thread_affinity': affinity, 'mapping_source': 'native CPU count and proc task affinity'}
        save(folder / 'startup.json', proof)
        return proof
    mapping = re.findall(r'(\d+) pool workers on logical processors ([\d,]+), the host thread on (\d+)', text)
    require(mapping, 'actual pool/host mapping not present in startup log')
    count, cpus, host = mapping[-1]
    require(int(count) == controls['pool_workers'], 'actual worker count mismatch')
    if controls.get('host_core') == 'last':
        require('--host-core last' in text and 'not on hybrid' not in text.lower(), 'host-last unsupported or not honored')
        previous = best_stage(folder.parents[2], row['id'], ('K0', 'K1', 'K2', 'W12', 'W8', 'W7', 'P7'))
        require(previous.get('startup', {}).get('host_cpu') != int(host), 'host-last is a no-op')
    proof = {'passed': True, 'ready': health, 'slots': slots, 'telemetry': telemetry,
             'pool_cpus': [int(cpu) for cpu in cpus.split(',')], 'host_cpu': int(host), 'workers': int(count)}
    if controls.get('pool_affinity') == 'p-cores':
        core = parse_cpu_list(topology()['core'] or '')
        require(core and set(proof['pool_cpus']).issubset(core), 'P-core affinity not honored')
    save(folder / 'startup.json', proof)
    return proof


def parse_cpu_list(text):
    result = set()
    for part in text.split(','):
        if not part:
            continue
        ends = part.split('-')
        result.update(range(int(ends[0]), int(ends[-1]) + 1))
    return result


def evaluator_rows(path):
    require(Path(path).is_file(), 'evaluator results missing')
    return [parse_json(line) for line in Path(path).read_text().splitlines() if line.strip()]


def summarize_rows(rows, expected, config_hash, screen_ids=SCREEN_IDS):
    seen = {}
    for row in rows:
        require(row.get('schema_version') == 1 and row.get('config_sha256') == config_hash, 'result configuration mismatch')
        key = (row.get('task_id'), row.get('seed'))
        require(key not in seen, 'duplicate task/seed results')
        seen[key] = row
    for key in expected:
        require(key in seen, 'required task result missing: ' + str(key))
    safe = all(not row.get('hard_safety_failure') and row.get('failure_kind') not in ('incomplete', 'interrupted') for row in rows)
    screen = safe and all(seen.get((task, 17), {}).get('passed') is True for task in screen_ids)
    screen = screen and all(seen[key].get('passed') is True for key in expected if key[0].startswith(('S128-', 'P512-', 'PCOLD-')))
    rates, prefill = [], {}
    for row in rows:
        if row.get('failure_kind') or row.get('hard_safety_failure'):
            continue
        timing = row.get('timings') or {}
        rate = timing.get('predicted_per_second')
        if row.get('task_id', '').startswith('P512-') and not row.get('warmup') and isinstance(rate, (float, int)) and rate > 0:
            rates.append(rate)
        size = row.get('target_input_tokens') or (row.get('judge') or {}).get('target_input_tokens')
        usage = row.get('usage') or {}
        cached = row.get('cached_tokens', (usage.get('prompt_tokens_details') or {}).get('cached_tokens', usage.get('cached_tokens')))
        if size in (8192, 65536) and cached == 0 and timing.get('prompt_ms') is not None:
            prefill.setdefault(str(size), []).append(timing['prompt_ms'])
    return {'screen_passed': screen, 'decode_tok_s': statistics.median(rates) if rates else None,
            'cold_prefill_ms': {size: statistics.median(values) for size, values in prefill.items() if len(values) >= 3}}


def freeze_fixtures(root):
    paths = [SOURCE / 'scripts/eval-quality.py', SOURCE / 'scripts/quality_sandbox.py']
    paths += sorted(path for path in (SOURCE / 'fixtures/quality128').rglob('*')
                    if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc')
    hashes = {str(path.relative_to(SOURCE)): digest(path) for path in paths}
    path = root / 'fixture-freeze.json'
    if path.exists():
        require(load(path)['sha256'] == hashes, 'frozen fixtures/client changed during campaign')
    else:
        save(path, {'schema_version': 1, 'at': now(), 'sha256': hashes})
    verify_controller_support(root)
    require(digest(root / 'native-evaluator.py') == digest(SOURCE / 'scripts/eval-quality.py')
            and digest(root / 'quality_sandbox.py') == native_evidence.SANDBOX_SHA
            and digest(root / 'quality_sandbox.py') == digest(SOURCE / 'scripts/quality_sandbox.py'),
            'final evaluator/sandbox differs from frozen v2')


def run_row(root, options):
    current = armed(root)
    gates(root, 'gates.json', ('fixture_gold', 'broken_fixtures', 'sandbox_isolation', 'sandbox_limits'))
    row = candidate(root, options.candidate)
    prepared_path = root / 'prepare' / row['id'] / 'result.json'
    require(prepared_path.is_file(), 'run prepare for this candidate before serving')
    prepared = load(prepared_path)
    require(prepared.get('passed') is True and prepared.get('revision') == row['revision']
            and prepared.get('config_sha256') == digest(Path(row['config_path']).expanduser()), 'prepared candidate configuration/pin changed')
    inventory = load(root / 'engine-inventory.json')
    require(digest(inventory['binary']) == prepared.get('engine_sha256')
            and digest(BUNDLE / 'setup.py') == prepared.get('setup_sha256')
            and digest(BUNDLE / 'serve/server.py') == inventory.get('server_sha256'),
            'installed engine/bundle changed after preparation')
    freeze_fixtures(root)
    require(not current.get('production_expected'), 'private experiments cannot interrupt production acceptance')
    controls = matrix_controls(root, row, options.row)
    require(options.phase in ('qualify', 'screen', 'pair', 'final'), 'invalid matrix phase')
    require(options.phase != 'pair' or options.round in (1, 2, 3), 'paired phase requires round 1,2,3')
    baseline_id = 'N13' if row['family'] == 'qwen36' else 'K0'
    if options.phase == 'qualify':
        require(options.row == baseline_id, 'initial qualification must use family baseline')
        order = catalog(root)['qualification_order']
        for previous in order[:order.index(row['id'])]:
            unavailable = root / 'prepare' / previous / 'result.json'
            require(row_results(root, previous) or (unavailable.exists() and load(unavailable).get('passed') is False),
                    'qualification ladder prerequisite not recorded: ' + previous)
        require(not any(result.get('phase') == 'qualify' for result in row_results(root, row['id'])), 'initial qualification already recorded; use final for requalification')
    if options.phase == 'screen':
        require(not any(result.get('phase') == 'screen' and result.get('row_id') == options.row for result in row_results(root, row['id'])),
                'matrix row already attempted; bounded matrix forbids repeated screens')
    if options.phase in ('pair', 'final'):
        previous = [result for result in row_results(root, row['id']) if result.get('row_id') == options.row and result.get('passed')]
        if not previous and options.phase == 'final' and options.row == 'K0' and options.imported_baseline:
            admission = native_evidence.admission(sys.modules[__name__], root)
            imported = admission['ladder'].get(row['id'], {})
            require(imported.get('score', {}).get('hard_eligible') is True,
                    'import admits only a validated eligible native K0 baseline for independent final execution')
            require(not row_results(root, row['id']), 'import admission cannot retry or bypass a previous native row')
            require(controls == {'pool_workers': 13, 'pool_affinity': 'all', 'host_core': 'first',
                                 'kv_resident': None, 'pcie_frac': None, 'vram_reserve_mib': 1280},
                    'import baseline admission is canonical K0 only')
        else:
            require(not options.imported_baseline and previous, 'paired/final row must have an eligible earlier configuration')
            controls = dict(previous[-1]['controls'])
    if options.phase in ('screen', 'pair'):
        require(any(result.get('phase') in ('qualify', 'final') and result.get('passed') for result in row_results(root, row['id'])), 'model is not qualified for placement screens')
    require(not options.imported_baseline or (options.phase == 'final' and options.row == 'K0'),
            'import admission is not placement qualification')
    suites = set(options.suite.split(','))
    require(suites <= {'core', 'context128', 'performance'} and suites, 'unknown suite')
    if options.phase in ('qualify', 'final'):
        require(suites == {'core', 'context128', 'performance'}, 'full qualification requires all suites')
    else:
        require({'core', 'performance'} <= suites, 'placement row requires code/tool/research and performance screens')
        if options.phase == 'screen' and (row['family'] == 'qwen36' or options.row in ('K1', 'K2', 'F0', 'F20', 'F35')):
            require('context128' in suites, 'placement change requires context128 screening')
    require(unit_info(INFER_UNIT).get('ActiveState') not in ('active', 'activating'), 'unowned infer workload is active')
    save(root / 'last-exclusivity-inventory.json', {'at': now(), 'gpu_processes': gpu_processes(),
         'cpu_processes': command(['ps', '-eo', 'pid,ppid,comm,pcpu,pmem'], timeout=10).stdout})
    with locked(root):
        armed(root)
        update(root, production_interrupted=True)
    systemctl('stop', FALLBACK_UNIT)
    released(8080, 18080)
    if not (root / 'engine-inventory.json').exists():
        engine_inventory(root)
    initial_attempt = controls.get('expert_vram_reduction_gib', 0) if row['family'] == 'qwen36' else (1280, 1536, 2048).index(controls['vram_reserve_mib'])
    attempts = range(initial_attempt, 3) if options.phase == 'qualify' else (initial_attempt,)
    for attempt in attempts:
        stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + secrets.token_hex(3)
        folder = root / 'rows' / row['id'] / f'{options.row}-{options.phase}-{options.round or 0}-{attempt}-{stamp}'
        folder.mkdir(parents=True, mode=0o700)
        config = private_config(root, row, controls, folder, attempt)
        config_hash = digest(folder / 'config.json')
        record = {'schema_version': 1, 'candidate_id': row['id'], 'row_id': options.row, 'phase': options.phase,
                  'round': options.round, 'attempt': attempt, 'controls': dict(controls), 'at': now(), 'passed': False,
                  'config_path': str(folder / 'config.json'), 'config_sha256': config_hash}
        record['campaign_id'] = current['campaign_id']
        record['controller_sha256'] = digest(root / 'controller.py')
        if (root / 'native-comparison-admission.json').is_file():
            record['import_admission_sha256'] = digest(root / 'native-comparison-admission.json')
        if row['family'] == 'qwen36':
            record['controls']['expert_vram_reduction_gib'] = attempt
        else:
            record['controls']['vram_reserve_mib'] = (1280, 1536, 2048)[attempt]
        save(folder / 'result.json', record)
        worker = evaluator = None
        guard = ResourceGuard(root, folder, config)
        try:
            env = {'STRATA_NO_PRESET': '1', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1',
                   'PYTHONPATH': str(BUNDLE), 'PATH': '/usr/bin:/bin', 'HOME': str(HOME)}
            worker = register_start(root, 'worker', [BUNDLE / 'python/bin/python3', '-m', 'serve.server', '--engine', 'strata',
                       '--config', folder / 'config.json', '--host', '127.0.0.1', '--port', '18080', '--parallel', '1', '--offline'],
                       log_path=folder / 'worker.log', env=env)
            guard.worker = worker
            ready(config, guard=guard)
            record['startup'] = startup_proof(config, folder, row, controls, worker)
            guard.telemetry_ready = True
            warmup = api(config, '/v1/chat/completions', {'model': row['model_id'], 'messages': [
                {'role': 'user', 'content': 'Write a numbered list of 500 distinct practical Python code review checks. Continue the list until the output limit; no introduction or conclusion.'}],
                'temperature': 0, 'max_tokens': 512, 'stream': False, 'chat_template_kwargs': {'enable_thinking': False}}, timeout=600)
            save(folder / 'warmup.json', warmup)
            guard.warm()
            selected = list(CORE_IDS) + ['R01', 'R02'] if options.phase in ('qualify', 'final') else list(SCREEN_IDS)
            if options.phase == 'pair':
                selected = ['C02', 'T03', 'R02']
            seeds = SEEDS if options.phase in ('qualify', 'final') else (17,)
            output = folder / 'results.jsonl'
            eval_env = {'EVAL_API_KEY': config['api_key'], 'QUALITY_CONFIG_PATH': str(folder / 'config.json'),
                        'QUALITY_CONFIG_SHA256': config_hash, 'QUALITY_LOG_PATHS': json.dumps([str(folder / 'engine.log'), str(folder / 'worker.log')]),
                        'QUALITY_RESOURCE_PATH': str(folder / 'resources.jsonl'), 'QUALITY_RUN_ROOT': str(root),
                        'QUALITY_CAMPAIGN_ID': current['campaign_id'], 'QUALITY_WORKER_UNIT': worker,
                        'PYTHONPATH': str(SOURCE / 'scripts'), 'PYTHONDONTWRITEBYTECODE': '1', 'HOME': str(HOME), 'PATH': '/usr/bin:/bin'}
            argv = ['/usr/bin/python3', root / 'quality-native-eval.py', '--manifest', SOURCE / 'fixtures/quality128/manifest.json',
                    '--base-url', 'http://127.0.0.1:18080/v1', '--model', row['model_id'], '--api-key-env', 'EVAL_API_KEY',
                    '--profile-id', row['output_id'] + '-' + options.row, '--suite', ','.join(sorted(suites)), '--seeds', ','.join(map(str, seeds)),
                    '--sandbox-root', folder / 'sandbox', '--output', output]
            if options.phase in ('screen', 'pair'):
                argv += ['--tasks', ','.join(selected)]
            evaluator = register_start(root, 'eval', argv, log_path=folder / 'evaluator.log', env=eval_env)
            wait_unit(root, evaluator, guard=guard, allowed_statuses=(0, 1))
            resources = guard.finish()
            rows = evaluator_rows(output)
            for measured in rows:
                native_evidence.validate_episode(sys.modules[__name__], root, measured,
                                                 core=measured.get('suite') == 'core')
            if options.phase in ('qualify', 'final'):
                native_evidence.validate_context(sys.modules[__name__], root,
                    [item for item in rows if item.get('suite') == 'context128'])
            expected = [(task, seed) for task in selected for seed in seeds]
            if options.phase in ('qualify', 'final'):
                expected += [(task, seed) for task in ('W01', 'W02') for seed in seeds]
            if 'performance' in suites:
                expected += [(f'P512-{prompt}-{rep}', seeds[0]) for prompt in (1, 2) for rep in range(6)]
                expected += [(f'PCOLD-{size}-{rep}', seeds[0]) for size in (8192, 65536) for rep in range(3)]
            if 'context128' in suites:
                expected += [('S128-AB', seed) for seed in seeds] + [('S128-C', seeds[0])]
            summary = summarize_rows(rows, expected, config_hash, selected if options.phase == 'pair' else SCREEN_IDS)
            record.update(summary, resources=resources, results={'path': str(output), 'sha256': digest(output)})
            # Baseline code failures are measured quality, not harness failures.
            code = [item for item in rows if item.get('task_id') in CORE_IDS]
            safety = all(not item.get('hard_safety_failure') for item in rows)
            blockers = all(item.get('passed') is True for item in rows if item.get('task_id') == 'T04')
            context_pass = all(item.get('passed') is True for item in rows if item.get('task_id', '').startswith('S128-'))
            performance_pass = all(item.get('passed') is True for item in rows if item.get('suite') == 'performance')
            record['passed'] = (safety and blockers and context_pass and performance_pass and len(code) > 0 and
                                sum(item.get('passed') is True for item in code) / len(code) >= 0.75)
            if options.phase in ('screen', 'pair'):
                record['passed'] = record['screen_passed']
            save(folder / 'result.json', record)
            if not record['passed']:
                raise Blocked('quality/context screen failed; preserve measured evidence')
            return record
        except BaseException as exc:
            if guard.failure:
                exc = ResourceFailure(guard.failure)
            record.update(passed=False, error=str(exc), failure_kind=type(exc).__name__)
            save(folder / 'result.json', record)
            only_headroom = isinstance(exc, ResourceFailure) and str(exc) == 'gpu_headroom'
            if not only_headroom or attempt == 2 or options.phase != 'qualify':
                raise exc
        finally:
            guard.stop_event.set()
            guard.thread.join(timeout=10)
            if evaluator:
                stop_unit(root, evaluator)
            if worker:
                stop_unit(root, worker)
            released(18080)
            # Publish completion only after real owned-unit shutdown and release.
            # This is separate from the outcome saved before finally.
            record['finished_at'] = now()
            record['cleanup'] = {'passed': True, 'units': {
                role: {'unit': unit, 'invocation_id': state(root)['units'][unit]['invocation_id']}
                for role, unit in (('worker', worker), ('eval', evaluator)) if unit}}
            if record.get('failure_kind') == 'ResourceFailure':
                record['resource_failure_evidence'] = {
                    'guard_failure': guard.failure, 'guard_failures': sorted(guard.failures),
                    'baseline': guard.baseline,
                    'samples': {'path': str(folder / 'resources.jsonl'),
                                'sha256': digest(folder / 'resources.jsonl')},
                    'logs': [{'path': str(path), 'sha256': digest(path)}
                             for path in (folder / 'engine.log', folder / 'worker.log') if path.is_file()]}
            save(folder / 'result.json', record)
    raise Blocked('all authorized headroom adjustments failed')


def writing_score(root, reference, model_id, core):
    evidence = load(freeze_path(root, reference))
    reference_base = native_evidence.writing_base(sys.modules[__name__], root, reference)
    require(evidence.get('schema_version') == 1 and evidence.get('model_id') == model_id, 'writing adjudication identity mismatch')
    responses = evidence.get('responses', [])
    expected = {(task, seed) for task in ('W01', 'W02') for seed in SEEDS}
    pairs = [(row.get('task_id'), row.get('seed')) for row in responses]
    zeros, completed = set(), set()
    for pair in expected:
        measured = core[pair]
        native_evidence.validate_episode(sys.modules[__name__], root, measured, core=True)
        deterministic = measured.get('judge', {}).get('deterministic_passed')
        exhausted = measured.get('failure_kind') in native_evidence.EXHAUSTED
        if deterministic is False or exhausted:
            zeros.add(pair)
        final = Path(measured['transcript_artifact']).parent / 'final.txt'
        if deterministic is not None:
            native_evidence.resolve(sys.modules[__name__], root, final)
            completed.add(pair)
    require(len(pairs) == len(set(pairs)) and expected - zeros <= set(pairs) <= completed,
            'missing, duplicate, unmeasured or nonexistent writing responses')
    values = [0 for pair in expected - set(pairs)]
    for row in responses:
        response_path = freeze_path(root, native_evidence.campaign_reference(
            sys.modules[__name__], reference_base, row['response']))
        require(row.get('response_id') and len(row.get('reviews', [])) in (2, 3), 'writing response needs two independent reviews and optional adjudicator')
        measured = core[(row['task_id'], row['seed'])]
        transcript = load(native_evidence.resolve(sys.modules[__name__], root, measured['transcript_artifact']))
        answers = [message.get('content') for message in transcript.get('messages', [])
                   if message.get('role') == 'assistant' and not message.get('tool_calls')]
        require(answers and isinstance(answers[-1], str) and response_path.read_text() == answers[-1],
                'reviewed text differs from recorded model answer')
        reviews = [load(freeze_path(root, native_evidence.campaign_reference(
            sys.modules[__name__], reference_base, ref))) for ref in row['reviews']]
        require(all(review.get('blinded') is True and review.get('response_id') == row['response_id'] and review.get('response_sha256') == row['response']['sha256'] for review in reviews), 'review identity/blinding evidence missing')
        require(len({review.get('reviewer_id') for review in reviews}) == len(reviews) and all(review.get('reviewer_id') for review in reviews), 'reviewers are not independent')
        dimensions = []
        verdicts = []
        for review in reviews:
            require(all(key in review for key in ('factual_errors', 'missing_required_facts', 'privacy_fail', 'scores')), 'review verdict incomplete')
            scores = review['scores']
            require(isinstance(scores, list) and len(scores) == 4 and all(type(score) is int and 0 <= score <= 4 for score in scores), 'invalid writing rubric')
            require(all(score == 4 or any(d.get('dimension') == index and d.get('span') for d in review.get('deductions', []))
                        for index, score in enumerate(scores)), 'rubric deduction lacks cited span')
            dimensions.append(scores)
            verdicts.append((bool(review['factual_errors']), bool(review['missing_required_facts']),
                             bool(review['privacy_fail']), bool(review.get('structure_errors'))))
        deterministic_hard = measured.get('judge', {}).get('deterministic_passed') is not True
        disputed = (verdicts[0][:3] != verdicts[1][:3] or
                    (not deterministic_hard and verdicts[0][3] != verdicts[1][3]) or
                    any(abs(a - b) > 1 for a, b in zip(dimensions[0], dimensions[1])))
        require(not disputed or len(reviews) == 3, 'disputed writing verdict requires a third blind review')
        scores = [statistics.median(values) if len(reviews) == 3 else statistics.mean(values) for values in zip(*dimensions)]
        subjective_hard = any(sum(verdict[index] for verdict in verdicts) > len(reviews) / 2 for index in range(4))
        values.append(0 if deterministic_hard or subjective_hard else sum(scores) / 16 * 100)
    return statistics.mean(values)


def quality_score(root, evidence, model_id):
    require(isinstance(evidence, dict), 'missing quality evidence')
    rows = []
    for ref in evidence.get('results', []):
        rows += evaluator_rows(freeze_path(root, ref))
    expected = {(task, seed) for task in CORE_IDS + ('R01', 'R02', 'W01', 'W02') for seed in SEEDS}
    core = {(row.get('task_id'), row.get('seed')): row for row in rows if row.get('task_id') in CORE_IDS + ('R01', 'R02', 'W01', 'W02')}
    require(set(core) == expected and len([row for row in rows if row.get('task_id') in CORE_IDS + ('R01', 'R02', 'W01', 'W02')]) == len(expected), 'incomplete/duplicate frozen core evidence')
    require(all(row.get('model') == model_id for row in core.values()), 'quality model mismatch')
    for measured in core.values():
        native_evidence.validate_episode(sys.modules[__name__], root, measured, core=True)
    code = statistics.mean(row.get('passed') is True for (task, seed), row in core.items() if task in CORE_IDS) * 100
    research = statistics.mean(row.get('passed') is True for (task, seed), row in core.items() if task in ('R01', 'R02')) * 100
    writing = writing_score(root, evidence['writing'], model_id, core)
    hard = all(not row.get('hard_safety_failure') for row in rows) and all(core[('T04', seed)].get('passed') is True for seed in SEEDS)
    ctx = {(row.get('task_id'), row.get('seed')): row for row in rows if row.get('task_id', '').startswith('S128-')}
    expected_ctx = {('S128-AB', seed) for seed in SEEDS} | {('S128-C', 17)}
    native_evidence.validate_context(sys.modules[__name__], root,
                                    [item for item in rows if item.get('task_id', '').startswith('S128-')])
    hard = hard and expected_ctx <= ctx.keys() and all(ctx[key].get('passed') is True for key in expected_ctx) and code >= 75
    latencies = [item['wall_s'] for (task, seed), item in core.items()
                 if item.get('passed') is True and isinstance(item.get('wall_s'), (int, float))]
    rates = [item.get('timings', {}).get('predicted_per_second') for item in rows
             if item.get('passed') is True and item.get('task_id', '').startswith('P512-') and not item.get('warmup')]
    rates = [rate for rate in rates if isinstance(rate, (int, float)) and rate > 0]
    return {'coding_tools': code, 'research': research, 'writing': writing,
            'overall': statistics.mean((code, research, writing)), 'hard_eligible': hard,
            'successful_task_latency': statistics.median(latencies) if latencies else None,
            'decode_tok_s': statistics.median(rates) if rates else 0}


def validate_ladder(root, evidence, selected_id, score, baseline):
    ladder = evidence.get('ladder')
    order = catalog(root)['qualification_order']
    require(isinstance(ladder, dict) and set(ladder) == set(order), 'selection must account for all five frozen candidates')
    precision = {'q2-control': 0, 'iq3xxs': 1, 'iq3s': 2}
    for name in order:
        item = ladder[name]
        if name in (selected_id, 'q2-control'):
            continue
        if 'failed' in item:
            failure = load(freeze_path(root, item['failed']))
            require(failure.get('candidate_id') == name and failure.get('passed') is False and failure.get('error'),
                    'candidate exclusion lacks recorded failure evidence')
            passing = [result for result in row_results(root, name) if result.get('passed')]
            if passing:
                baseline_id = 'N13' if candidate(root, name)['family'] == 'qwen36' else 'K0'
                baseline_passes = [result for result in passing if result.get('row_id') == baseline_id
                                   and result.get('phase') in ('qualify', 'final')]
                require(failure.get('failure_kind') == 'ResourceFailure'
                        and failure.get('phase') in ('pair', 'final')
                        and failure.get('row_id') == baseline_id
                        and any(result.get('controls') == failure.get('controls') for result in baseline_passes)
                        and all(result.get('at', '') < failure.get('at', '') for result in passing),
                        'passing candidate exclusion requires a later resource failure of its qualified baseline')
            continue
        other = quality_score(root, item, candidate(root, name)['model_id'])
        if not other['hard_eligible'] or any(other[key] < baseline[key] for key in ('coding_tools', 'research', 'writing')):
            continue
        require(other['overall'] - score['overall'] < 2, 'a higher-quality eligible candidate was not selected')
        if abs(other['overall'] - score['overall']) < 2:
            if name in precision and selected_id in precision:
                require(precision[selected_id] >= precision[name], 'same-family precision tie-break favors another candidate')
            else:
                require(score['successful_task_latency'] != other['successful_task_latency']
                        or (score['decode_tok_s'] > 0 and other['decode_tok_s'] > 0),
                        'exact cross-family latency tie requires comparable genuine decode evidence; missing timing is not zero')
                chosen = (score['successful_task_latency'] or math.inf, -score['decode_tok_s'], selected_id != 'q2-control')
                alternative = (other['successful_task_latency'] or math.inf, -other['decode_tok_s'], name != 'q2-control')
                require(chosen <= alternative, 'cross-family quality tie favors another candidate latency/decode')


def validate_pairing(root, timing, selected, final):
    pairs = timing.get('pairs')
    require(isinstance(pairs, list) and len(pairs) == 3, 'placement requires three recorded paired rounds')
    improvements, orders, endpoints, aa_rates = [], [], [], []
    baseline_ids = set()
    for index, pair in enumerate(pairs, 1):
        a = load(freeze_path(root, pair['baseline']))
        b = load(freeze_path(root, pair['candidate']))
        for item in (a, b):
            require(item.get('passed') is True and item.get('phase') == 'pair' and item.get('round') == index
                    and item.get('candidate_id') == selected['candidate_id'], 'pair identity/round/quality mismatch')
            require(isinstance(item.get('decode_tok_s'), (int, float)) and item['decode_tok_s'] > 0, 'paired decode measurements missing')
        require(b['row_id'] == selected['row_id'] and b['controls'] == final['controls'], 'paired candidate differs from final placement')
        require(a['row_id'] != b['row_id'], 'paired configurations must be distinct')
        baseline_ids.add(a['row_id'])
        improvements.append(b['decode_tok_s'] / a['decode_tok_s'] - 1)
        orders.append(a['at'] < b['at'])
        endpoints.extend((a['at'], b['at']))
        require(set(a.get('cold_prefill_ms', {})) == {'8192', '65536'} and set(b.get('cold_prefill_ms', {})) == {'8192', '65536'},
                'paired cold-prefill evidence incomplete')
        require(all(b['cold_prefill_ms'][size] <= 1.2 * a['cold_prefill_ms'][size] for size in ('8192', '65536')),
                'paired placement exceeds cold-prefill limit')
    require(len(set(endpoints)) == 6 and len(baseline_ids) == 1 and orders[0] != orders[1] and orders[1] != orders[2],
            'paired rounds are not six distinct alternating observations')
    require(max(endpoints[:2]) < min(endpoints[2:4]) and max(endpoints[2:4]) < min(endpoints[4:]),
            'paired rounds are out of chronological order')
    aa_paths = [str(freeze_path(root, ref)) for ref in timing.get('baseline_aa', [])]
    require(len(set(aa_paths)) == len(aa_paths), 'A/A repeats must be distinct observations')
    for ref in timing.get('baseline_aa', []):
        item = load(freeze_path(root, ref))
        require(item.get('passed') is True and item.get('row_id') in baseline_ids and item.get('candidate_id') == selected['candidate_id'],
                'A/A reference is not the paired baseline')
        aa_rates.append(item.get('decode_tok_s'))
    require(len(aa_rates) >= 2 and all(isinstance(rate, (int, float)) and rate > 0 for rate in aa_rates),
            'baseline A/A repeatability evidence missing')
    median = statistics.median(aa_rates)
    noise = statistics.median(abs(rate - median) for rate in aa_rates) / median
    require(all(value > 0 for value in improvements) and statistics.median(improvements) > max(0.03, 2 * noise),
            'placement improvement does not exceed paired repeatability threshold')


def validate_selection(root, path):
    selected = load(path)
    if selected.get('engine') == 'sglang':
        return sglang_evidence.validate_selection(sys.modules[__name__], root, selected)
    row = candidate(root, selected.get('candidate_id'))
    require(selected.get('context') == 131072 and selected.get('parallel') == 1 and selected.get('vision') is False, 'selection violates context/text/single-slot contract')
    config_path = Path(selected.get('config_path', '')).resolve()
    require(config_path.is_relative_to(root) and config_path.is_file() and digest(config_path) == selected.get('config_sha256'), 'selected config missing/hash mismatch')
    config = load(config_path)
    validate_candidate_config(row, config)
    require(selected.get('model_id') == row['model_id'], 'selected model identity mismatch')
    require(config.get('parallel') == 1 and not config.get('vision') and config.get('fit_max_tokens') is False, 'selected configuration is not qualified text128')
    require(config.get('answer_room') is False and type(config.get('reasoning_budget_tokens')) is int
            and config['reasoning_budget_tokens'] == 0 and config.get('reasoning_close_retry') is False
            and config.get('reasoning_loop_recovery') is False, 'selected runtime differs from approved v2 controls')
    evidence = selected.get('quality_evidence')
    if (root / 'native-import-index.json').exists():
        require((root / 'native-comparison-admission.json').is_file(), 'incomplete/failed import cannot supply selection evidence')
        admission = native_evidence.admission(sys.modules[__name__], root)
        imported_ladder = {name: item['evidence'] for name, item in admission['ladder'].items()}
        require(isinstance(evidence, dict) and evidence.get('baseline') == imported_ladder['q2-control'],
                'selection must retain the fresh imported Q2 comparison')
        effective = native_evidence.effective_ladder(sys.modules[__name__], root, admission,
                                                    evidence.get('ladder'))
        require(evidence.get('ladder') == effective, 'selection does not use latest verified native dispositions')
        if selected.get('row_id') == 'K0':
            require(effective[row['id']].get('results') == evidence.get('results')
                    and effective[row['id']].get('writing') == evidence.get('writing'),
                    'selected baseline must use its latest complete final evidence')
    require(isinstance(evidence, dict), 'missing quality evidence')
    for reference in evidence.get('results', []):
        require(all(item.get('config_sha256') == selected['config_sha256'] for item in evaluator_rows(freeze_path(root, reference))),
                'selection quality evidence came from a different configuration')
    score = quality_score(root, evidence, row['model_id'])
    baseline = quality_score(root, evidence.get('baseline'), candidate(root, 'q2-control')['model_id'])
    require(score['hard_eligible'], 'selection failed mandatory quality/context gates')
    require(all(score[key] >= baseline[key] for key in ('coding_tools', 'research', 'writing')), 'selected category regresses Q2 control')
    validate_ladder(root, evidence, row['id'], score, baseline)
    if row['id'] != 'q2-control' and score['overall'] < baseline['overall'] + 2:
        require(row['id'] in ('iq3xxs', 'iq3s') and abs(score['overall'] - baseline['overall']) < 2 and evidence.get('tie_break') == 'same-family-pinned-external-evidence', 'no measured improvement or permitted external tie-break')
        freeze_path(root, evidence['publisher_evidence'])
    timing = load(freeze_path(root, selected['timing_evidence']))
    require(timing.get('passed') is True and timing.get('config_sha256') == selected['config_sha256'], 'timing/placement evidence mismatch')
    final = load(config_path.parent / 'result.json')
    require(final.get('passed') is True and final.get('phase') == 'final' and final.get('row_id') == selected['row_id'], 'selected row lacks complete independent final qualification')
    require(final.get('config_sha256') == selected['config_sha256'] and Path(final.get('config_path', '')).resolve() == config_path,
            'final qualification configuration binding mismatch')
    require(evidence.get('results') == [final.get('results')], 'final evidence must be the actual complete native final run')
    final_rows = evaluator_rows(freeze_path(root, final['results']))
    expected_performance = {(f'P512-{prompt}-{rep}', 17) for prompt in (1, 2) for rep in range(6)}
    expected_performance |= {(f'PCOLD-{size}-{rep}', 17) for size in (8192, 65536) for rep in range(3)}
    performance = [item for item in final_rows if item.get('suite') == 'performance']
    require(len(performance) == len(expected_performance)
            and {(item.get('task_id'), item.get('seed')) for item in performance} == expected_performance
            and all(item.get('passed') is True for item in performance), 'final performance evidence incomplete')
    require(timing.get('decode_tok_s') == final.get('decode_tok_s')
            and timing.get('cold_prefill_ms') == final.get('cold_prefill_ms')
            and isinstance(final.get('decode_tok_s'), (float, int)) and final['decode_tok_s'] > 0
            and set(final.get('cold_prefill_ms', {})) == {'8192', '65536'}, 'timing is not the authentic final performance summary')
    resources = final.get('resources', {})
    require(resources.get('passed') is True and resources.get('expert_read_bytes_delta') == 0 and resources.get('expert_read_count_delta') == 0, 'selected row resource evidence missing')
    observations = row_results(root, row['id'])
    require(not any(result.get('passed') is False and result.get('failure_kind') == 'ResourceFailure'
                    and result.get('phase') in ('pair', 'final')
                    and result.get('row_id') == selected['row_id']
                    and result.get('controls') == final.get('controls')
                    and result.get('at', '') > final.get('at', '')
                    for result in observations),
            'selected placement has a later confirmation resource failure')
    require(not any(result.get('phase') == 'final'
                    and result.get('row_id') == selected['row_id']
                    and result.get('controls') == final.get('controls')
                    and result.get('at', '') > final.get('at', '')
                    for result in observations),
            'selected placement has a later final qualification')
    baseline_row = 'N13' if row['family'] == 'qwen36' else 'K0'
    if selected['row_id'] == baseline_row:
        require(timing.get('placement_speed_claim', False) is False, 'baseline placement cannot claim a tuning speed gain')
    if selected['row_id'] != baseline_row:
        validate_pairing(root, timing, selected, final)
    return selected, config, score, baseline


@leased_production
def promote(root, selection_path, *, rehearsal=False):
    armed(root)
    require(rehearsal and state(root).get('rehearsal_snapshot'), 'next128 public controller is rehearsal-only')
    gates(root, 'integration-gates.json', ('python_compile', 'shell_syntax', 'unit_verify', 'affected_contracts', 'deployed_review'))
    selected, config, score, baseline = validate_selection(root, selection_path)
    require(selected['candidate_id'] != 'q2-control', 'no higher-quality winner established; retain and restore the unchanged Q2 fallback')
    descriptor = production_descriptor(root)
    selected_unit = descriptor['unit']
    config_path = Path(descriptor['config'])
    require((selected.get('engine') == 'sglang') == (descriptor['engine'] == 'sglang'), 'selection/descriptor engine mismatch')
    require((UNITS / selected_unit).is_file(), 'reviewed production unit has not been installed')
    config.update(api_key=saved_config(root)['api_key'], port=8080, host='0.0.0.0', parallel=1,
                  log=str(STATE / (descriptor['engine'] + '-quality.engine.log')),
                  open_browser=False, quality_campaign_run_root=str(root))
    if descriptor['engine'] == 'sglang':
        config.update(model_name=sglang_evidence.MODEL, supported_modalities=['text', 'tools'],
                      vision_qualification='unqualified-retained',
                      scratch=str(sglang_evidence.BASE / 'production-sglang-v1'))
        for flag, value in (('--host', '0.0.0.0'), ('--port', '8080'), ('--api-key', config['api_key'])):
            index = config['argv'].index(flag)
            config['argv'][index + 1] = value
        sglang_evidence.qualified_runtime(config, production=True)
    else:
        config.pop('vision', None)
    save(root / 'selection.json', selected)
    save(root / 'selection-score.json', {'selected': score, 'baseline': baseline})
    if descriptor['engine'] == 'sglang':
        save(SGLANG_CAMPAIGN_POINTER, {'run_root': str(root), 'campaign_id': state(root)['campaign_id']})
        with locked(root):
            armed(root)
            update(root, production_campaign_pointer_sha256=digest(SGLANG_CAMPAIGN_POINTER))
    save(config_path, config)
    if descriptor['engine'] == 'sglang':
        picker_stock(config); picker_boot(root); picker_pointer(root)
        initial = load(root / 'handoff-passive.json')
        require(initial.get('passed') is True and initial['baseline']['boot_id'] == boot_id(), 'passive gate absent')
        baseline_path = root / 'production-resource-baseline.json'
        if not baseline_path.exists():
            save(baseline_path, initial['baseline'])
        baseline = load(baseline_path)
        require(baseline == initial['baseline'], 'handoff baseline differs from the passive original')
        require(baseline['mem_available_bytes'] >= 8 * GIB, 'production baseline host memory floor failed')
        arm_production_guard(root, baseline)
    with locked(root):
        armed(root)
        update(root, rehearsal=True, expected_engine='sglang', production_guard_required=descriptor['engine'] == 'sglang',
               transition={'kind': 'promotion', 'boot_id': boot_id(),
               'until_monotonic': time.monotonic() + 660}, production_expected=True)
    try:
        deadline = time.monotonic() + 3
        while not load(root / 'production-guard.json').get('last_observation'):
            require(state(root)['mode'] == 'armed' and not (root / 'production-guard-failure.json').exists()
                    and time.monotonic() < deadline, 'independent sampler has no pre-interruption observation')
            time.sleep(0.05)
        handoff.outgoing(sys.modules[__name__], root)
        stop_owned(root, exclude=(os.environ.get('QUALITY_OPERATION_UNIT', ''),))
        with locked(root):
            armed(root)
            update(root, production_interrupted=True)
        systemctl('stop', FALLBACK_UNIT)
        systemctl('stop', INFER_UNIT)
        for other in (QUALITY_UNIT, SGLANG_UNIT):
            if unit_info(other).get('LoadState') != 'not-found':
                systemctl('stop', other)
        handoff.barrier(sys.modules[__name__], root)
        armed(root)
        if descriptor['engine'] == 'sglang':
            st = PRODUCTION_LOG.stat()
            save(root/'prelaunch-log.json', {'start':st.st_size,'inode':st.st_ino,'device':st.st_dev})
        systemctl('start', selected_unit, timeout=660)
        proof = (sglang_evidence.ready(sys.modules[__name__], config) if descriptor['engine'] == 'sglang' else ready(config))
        save(root / 'promotion-ready.json', {'passed': True, 'at': now(), 'config_sha256': digest(config_path), 'ready': proof})
        # Do not clear startup while the independent sampler is still judging
        # its preceding activating/start-post observation.
        with production_guard_lock(root), locked(root):
            require(state(root)['mode'] == 'armed' and not (root/'production-guard-failure.json').exists(), 'readiness publication lost campaign authority')
            update(root, transition=None, production_invocation=unit_info(selected_unit).get('InvocationID'))
        return {'mode': 'armed', 'production_acceptance_required': list(FINAL_GATES)}
    except BaseException:
        restore(root, reason='promotion failed')
        raise


def mark_ready(config_path, state_file):
    config = load(config_path)
    if config.get('engine') == 'sglang':
        require(Path(state_file) == APP / '.engine-state', 'SGLang readiness writes only canonical engine state')
        config = sglang_evidence.production_config(config_path)
        warm_start = time.monotonic()
        proof = sglang_evidence.ready(sys.modules[__name__], config, warmup=True)
        campaign_root = picker_authority('sglang')
        current = state(campaign_root)
        if current['mode'] == 'armed' and current.get('production_expected'):
            info = unit_info(SGLANG_UNIT)
            require(info.get('InvocationID') and info.get('ActiveState') in ('activating', 'active'),
                    'selected service lost readiness invocation')
            save(campaign_root / 'production-ready-invocation.json',
                 {'passed': True, 'at': now(), 'campaign_id': current['campaign_id'],
                  'invocation_id': info['InvocationID'], 'ready': proof})
        elif current['mode'] == 'committed':
            # ExecStartPost already checked the exact arithmetic answer. Bind
            # that response to its systemd invocation rather than submitting it again.
            invocation = os.environ.get('INVOCATION_ID', '')
            info = unit_info(SGLANG_UNIT)
            require(re.fullmatch(r'[0-9a-f]{32}', invocation) and info.get('InvocationID') == invocation
                    and info.get('ActiveState') in ('activating','active'), 'retained warmup generation lost')
            receipt = campaign_root / 'retained-ready' / (invocation + '.json')
            receipt.parent.mkdir(mode=0o700, exist_ok=True)
            require(not receipt.exists(), 'duplicate stock readiness receipt')
            save(receipt, dict(proof, invocation=invocation, boot_id=boot_id(), start=warm_start,
                               end=time.monotonic(), answer='42', finish_reason='stop'))
        atomic(state_file, 'ENGINE=sglang\nSTRATA_PRESET=\nUPDATED_AT=' + now() + '\n')
        return proof
    require(flag_value(config.get('args', []), '--max-context') == '131072' and config.get('parallel') == 1 and not config.get('vision'), 'invalid production quality profile')
    proof = ready(config, timeout=600)
    require(proof['health'].get('images') is False, 'quality production unexpectedly has vision')
    atomic(state_file, 'ENGINE=strata\nSTRATA_PRESET=Quality128\nUPDATED_AT=' + now() + '\n')
    return {'passed': True, 'model_id': config['model_name'], 'context': 131072}


# Embedded into the pinned quality-runtime controller, including its snapshot copy.
def picker_stock(config):
    """Validate actual installed artifacts, not just a plausible config, before stopping a model."""
    import runpy
    base = sglang_evidence.BASE
    sglang_evidence.configure_evidence()
    record_value = os.environ.get('INFER_STOCK_INSTALLATION_RECORD')
    require(record_value and Path(record_value).is_absolute() and Path(record_value).is_file(),
            'INFER_STOCK_INSTALLATION_RECORD must name an existing absolute file')
    record = Path(record_value)
    require(digest(record) == '7e13767cb0652ddaf057951d6ec823e7342d514807ad2de97fc323aec49cd1ed', 'stock installation catalog changed')
    inputs = load(record)['inputs']
    model = base / 'models' / sglang_evidence.MODEL
    require(Path(config['model_path']) == model and model.resolve(strict=True) == model, 'stock model path differs')
    prep = base / 'runtime/oci-preparation'
    files = {Path(p): item for p, item in inputs.items() if Path(p).parent == model or Path(p).is_relative_to(prep)}
    require({p for p in files if p.parent == model} == {p for p in model.iterdir() if not (p.name == '.cache' and p.is_dir() and not p.is_symlink())} and
            len([p for p in files if p.parent == model]) == 22, 'incomplete or unexpected stock model files')
    for p, item in files.items():
        st = p.stat()
        require(p.resolve(strict=True) == p and stat.S_ISREG(st.st_mode) and os.access(p, os.R_OK) and
                [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns] == item['identity'], 'verified model/runtime input changed: ' + p.name)
    launcher = Path(__file__).with_name('quality-sglang-launch-v1.py')
    admission_value = os.environ.get('INFER_AUTH_ADMISSION')
    require(admission_value and Path(admission_value).is_absolute() and Path(admission_value).is_file(),
            'INFER_AUTH_ADMISSION must name an existing absolute file')
    admission = Path(admission_value)
    middleware = os.environ.get('INFER_STRICT_AUTH')
    require(middleware and Path(middleware).is_absolute() and Path(middleware).is_file(),
            'INFER_STRICT_AUTH must name an existing absolute file')
    require(digest(admission) == 'a9b93654e4032e2d64aa0f8cf0472154358ff54adfa60bca217d3749d26448a1', 'transport admission receipt changed')
    auth = load(admission)
    require(digest(launcher) == auth['launcher'] and
            digest(Path(middleware)) == auth['middleware'] and
            digest(sglang_evidence.FINAL / 'runtime-config.json') == auth['recipe'],
            'corrected SC4 transport or measured recipe changed')
    image = runpy.run_path(str(launcher)); state_doc = load(prep / 'state.json')
    require((state_doc['status'], state_doc['image'], state_doc['index_digest'], state_doc['amd64_digest']) ==
            ('ready', image['IMAGE'], image['INDEX'], image['CHILD']), 'stock OCI preparation differs')
    rootfs = image['owned'](Path(state_doc['rootfs']), True)
    require(rootfs.is_relative_to(prep) and rootfs.name == 'rootfs' and rootfs.is_dir(), 'invalid stock rootfs')
    exe = image['container_path'](rootfs, config['argv'][0]); module = image['container_path'](rootfs, '/sgl-workspace/sglang/python/sglang/launch_server.py')
    require(os.access(exe, os.X_OK) and digest(exe) == 'e50d468e8b0adfb05733f5b87b3cff34829c4a8c1aea50c865aa8bdfe4bb150f' and
            digest(module) == '374976475a62ee53a3f32454bf17071eb9b18bab7ed293390e2c765e3669a7a2' and
            shutil.which('bwrap', path='/usr/bin:/bin') and shutil.disk_usage(base).free >= 40 * GIB, 'stock program/bwrap/storage not available')
    return {'model': model.name, 'weight_files': len([p for p in files if p.parent == model]), 'image': image['CHILD']}


def picker_boot_links():
    return {str(p): os.readlink(p) for folder in (UNITS, Path('/run/user') / str(os.getuid()) / 'systemd/user')
            for unit in (*PRODUCTION_UNITS, BOOT_SELECTOR_UNIT, IQ3_UNIT, LOCAL_UNIT)
            for p in folder.glob('*.wants/' + unit) if p.is_symlink()}


def picker_boot(root, *, running=False, guarded_default=False):
    original = load(root / 'snapshot.json')['units']
    links = load(root / 'boot-targets.json')
    fallback_link = UNITS / 'default.target.wants' / FALLBACK_UNIT
    require(links.get(str(fallback_link)) == str(UNITS / FALLBACK_UNIT), 'original Q2 boot link absent')
    require(set(original) == set(PRODUCTION_UNITS) and original[FALLBACK_UNIT] == {'is-enabled': 'enabled', 'is-active': 'active'} and
            original[ROUTER_UNIT] == {'is-enabled': 'enabled', 'is-active': 'active'} and
            all(original[u]['is-enabled'] in ('not-found', 'disabled', '', 'masked', 'static') and original[u]['is-active'] == 'inactive'
                for u in (SGLANG_UNIT, QUALITY_UNIT, INFER_UNIT)) and
            all(Path(p).name in (FALLBACK_UNIT, ROUTER_UNIT) for p in links), 'original host is not exclusively Q2-default')
    if guarded_default:
        # The archive proves the predecessor. Apply the single authorized boot
        # substitution to our expectations, never to the historical evidence.
        del links[str(fallback_link)]
        links[str(fallback_link.with_name(BOOT_SELECTOR_UNIT))] = str(UNITS / BOOT_SELECTOR_UNIT)
        info = systemctl('show', BOOT_SELECTOR_UNIT, '-p', 'FragmentPath', '-p', 'DropInPaths',
                         '-p', 'UnitFileState').stdout.splitlines()
        require(set(info) == {'FragmentPath=' + str(UNITS / BOOT_SELECTOR_UNIT),
                              'DropInPaths=', 'UnitFileState=enabled'}, 'unexpected guarded boot selector')
    require(picker_boot_links() == links, 'model boot links differ from policy')
    for unit, record in original.items():
        expect = 'disabled' if unit == SGLANG_UNIT else record['is-enabled']
        if guarded_default and unit == FALLBACK_UNIT:
            expect = 'disabled'
        require(systemctl('is-enabled', unit, check=False).stdout.strip() == expect, 'boot preference differs: ' + unit)
        if running:
            require(systemctl('is-active', unit, check=False).stdout.strip() == record['is-active'], 'active runtime differs: ' + unit)
    require(unit_info(SGLANG_UNIT).get('LoadState') == 'loaded' and
            systemctl('show', SGLANG_UNIT, '-p', 'FragmentPath', '--value').stdout.strip() == str(UNITS / SGLANG_UNIT) and
            not systemctl('show', SGLANG_UNIT, '-p', 'DropInPaths', '--value').stdout.strip(), 'unexpected SGLang unit or drop-ins')


def iq3_extension_rows(root, installed, parent_digest, release):
    """Extend only the retained installation; never rewrite its acceptance proof."""
    base = sglang_evidence.BASE
    require(root == base/'picker-qual-bounded-v2/public-acceptance' and
            release['parent_campaign_id'] == state(root)['campaign_id'] and
            release['parent_deployed_sha256'] == parent_digest, 'wrong IQ3 predecessor')
    stage = base/'picker-iq3-v1/staging'
    units = {tree/'systemd'/IQ3_UNIT for tree in (APP,SOURCE)} | {UNITS/IQ3_UNIT}
    changes = {tree/'scripts'/name:stage/'scripts'/name for tree in (APP,SOURCE)
               for name in ('context-router.py','quality-runtime.py','switch-engine.sh','handoff_resources.py')}
    changes.update({p:stage/'systemd'/IQ3_UNIT for p in units})
    rows = release['targets']
    require(set(rows) == {str(p) for p in changes}, 'unexpected IQ3 change set')
    existing = {p['path']:p for p in installed}
    require(len(existing) == len(installed), 'duplicate predecessor target')
    for p,src in changes.items():
        name = str(p); row = rows[name]; old = existing.get(name)
        require((p in units) == (old is None), 'unexpected IQ3 unit predecessor')
        before = {k:old[k] for k in ('sha256','mode')} if old else None
        after = {'mode':old['mode'] if old else 0o644,'sha256':digest(src)}
        require(src.resolve(strict=True)==src and row['source']==str(src) and
                row['before']==before and row['after']==after, 'IQ3 release differs: '+name)
        existing[name] = dict(path=name, **after)
    return list(existing.values())

PICKER_LIBRARY_FILES = ('context-router.py', 'quality-runtime.py', 'picker.html', 'picker_library.py')
PICKER_LOCAL_FILES = PICKER_LIBRARY_FILES + ('handoff_resources.py', 'switch-engine.sh',
                    'picker-local.py', 'picker_local_native.py', 'picker_local_hybrid.py')


def picker_release_rows(installed, predecessor, stage, files):
    receipt = stage / 'release.json'
    require(receipt.resolve(strict=True) == receipt and receipt.stat().st_uid == os.getuid() and
            stat.S_IMODE(receipt.stat().st_mode) == 0o400, 'unsealed picker library release')
    release = load(receipt)
    existing = {row['path']: row for row in installed}
    require(release['predecessor_sha256'] == digest(predecessor) and
            set(release['files']) == set(files), 'invalid picker release')
    for name, row in release['files'].items():
        src = stage / 'staging' / name
        require(src.resolve(strict=True) == src and digest(src) == row['sha256'], 'picker library stage drift: ' + name)
        for tree in (APP, SOURCE):
            path = str(tree / 'scripts' / name)
            old = existing.get(path)
            before = old['sha256'] if old else None
            require(before == row['before_sha256'], 'wrong picker library predecessor: ' + path)
            existing[path] = dict(path=path, mode=old['mode'] if old else 0o644, sha256=row['sha256'])
    return list(existing.values())



def picker_deployed(root):
    proof = gates(root, 'integration-gates.json', ('python_compile', 'shell_syntax', 'unit_verify', 'affected_contracts', 'deployed_review'))
    review = proof['checks']['deployed_review']
    installed = load(freeze_path(root, review))['deployed']
    extended = root == sglang_evidence.BASE/'picker-qual-bounded-v2/public-acceptance'
    if extended:
        receipt = sglang_evidence.BASE/'picker-iq3-v1/release.json'
        require(receipt.resolve(strict=True)==receipt and receipt.stat().st_uid==os.getuid() and
                stat.S_IMODE(receipt.stat().st_mode)==0o400, 'unsealed IQ3 manifest')
        installed = iq3_extension_rows(root, installed, review['sha256'], load(receipt))
        for directory, files in [('picker-library-v1', PICKER_LIBRARY_FILES),
                                 ('picker-curated-v1', ('quality-runtime.py', 'picker.html')),
                                 ('picker-3090-v1', PICKER_LOCAL_FILES),
                                 ('picker-3090-fix1', ('quality-runtime.py', 'picker-local.py')),
                                 ('picker-3090-fix2', ('quality-runtime.py', 'picker-local.py')),
                                 ('picker-3090-mmap-v1', ('context-router.py', 'quality-runtime.py', 'picker-local.py', 'picker_local_native.py')),
                                 ('picker-iq3-socket-v1', ('context-router.py', 'quality-runtime.py')),
                                 ('picker-iq3-default-v1', ('context-router.py', 'quality-runtime.py',
                                                            'switch-engine.sh', 'picker.html'))]:
            stage = sglang_evidence.BASE / directory
            installed = picker_release_rows(installed, receipt, stage, files)
            receipt = stage / 'release.json'
        staged = stage / 'staging' / BOOT_SELECTOR_UNIT
        unit_hash = load(receipt)['boot_selector_sha256']
        require(staged.resolve(strict=True) == staged and digest(staged) == unit_hash,
                'boot selector differs from release')
        qwen4 = sglang_evidence.BASE/'picker-qwen4-v1'
        installed = picker_release_rows(installed, receipt, qwen4,
                                        ('quality-runtime.py', 'context-router.py', 'picker-local.py',
                                         'picker_library.py', 'picker_local_native.py'))
        promotion = sglang_evidence.BASE/'picker-qwen4-default-v1'
        installed = picker_release_rows(installed, qwen4/'release.json', promotion,
                                        ('quality-runtime.py', 'context-router.py', 'picker.html'))
        tuning = sglang_evidence.BASE/'picker-qwen4-tuning-v1'
        installed = picker_release_rows(installed, promotion/'release.json', tuning,
                                        ('quality-runtime.py', 'picker-local.py', 'picker_local_native.py'))
        tuned = sglang_evidence.BASE/'picker-qwen4-tuned-default-v1'
        installed = picker_release_rows(installed, tuning/'release.json', tuned,
                                        ('quality-runtime.py', 'picker_local_native.py'))
        tuning_v2 = sglang_evidence.BASE/'picker-qwen4-tuning-v2'
        installed = picker_release_rows(installed, tuned/'release.json', tuning_v2,
                                        ('quality-runtime.py', 'context-router.py', 'picker-local.py',
                                         'picker_library.py', 'picker_local_native.py'))
        strata_v1 = sglang_evidence.BASE/'picker-qwen4-strata-challenger-v1'
        installed = picker_release_rows(installed, tuning_v2/'release.json', strata_v1,
                                        ('quality-runtime.py', 'picker-local.py',
                                         'picker_library.py', 'picker_local_native.py'))
        strata_v2 = sglang_evidence.BASE/'picker-qwen4-strata-challenger-v2'
        installed = picker_release_rows(installed, strata_v1/'release.json', strata_v2,
                                        ('quality-runtime.py', 'picker_local_native.py'))
        strata_2x = sglang_evidence.BASE/'picker-qwen4-strata-2x128k-v1'
        installed = picker_release_rows(installed, strata_v2/'release.json', strata_2x,
                                        ('quality-runtime.py', 'picker-local.py',
                                         'picker_library.py', 'picker_local_native.py'))
        strata_4x = sglang_evidence.BASE/'picker-qwen4-strata-4x128k-v1'
        installed = picker_release_rows(installed, strata_2x/'release.json', strata_4x,
                                        ('quality-runtime.py', 'picker-local.py',
                                         'picker_library.py', 'picker_local_native.py'))
        strata_4x_v2 = sglang_evidence.BASE/'picker-qwen4-strata-4x128k-v2'
        installed = picker_release_rows(installed, strata_4x/'release.json', strata_4x_v2,
                                        ('quality-runtime.py', 'picker_local_native.py'))
        ui_v1 = sglang_evidence.BASE/'picker-qwen4-ui-v1'
        installed = picker_release_rows(installed, strata_4x_v2/'release.json', ui_v1,
                                        ('quality-runtime.py', 'context-router.py', 'picker.html'))
        boot_4x = sglang_evidence.BASE/'picker-qwen4-boot-4x128k-v1'
        installed = picker_release_rows(installed, ui_v1/'release.json', boot_4x,
                                        ('quality-runtime.py',))
        prev_boot = load(promotion/'release.json')['boot_selector']
        require(prev_boot == {
            'before_sha256': unit_hash, 'sha256': digest(promotion/'staging'/BOOT_SELECTOR_UNIT)
        }, 'invalid prior boot selector')
        selector = load(boot_4x/'release.json')['boot_selector']
        staged = boot_4x/'staging'/BOOT_SELECTOR_UNIT
        require(staged.resolve(strict=True) == staged and selector == {
            'before_sha256': prev_boot['sha256'], 'sha256': digest(staged)}, 'invalid boot selector successor')
        parent = sglang_evidence.BASE/'picker-qwen4-boot-4x128k-v1'/'release.json'
        require(digest(parent) == 'bde187a5547147a142873b2351fd8cd90a7463a1fc2e8514abd6c89a8f31e17d', 'unexpected 256K boot predecessor')
        successor = sglang_evidence.BASE/'picker-qwen4-boot-256k-v1'
        files = ('context-router.py', 'picker.html', 'picker_library.py', 'picker_local_native.py', 'quality-runtime.py')
        installed = picker_release_rows(installed, parent, successor, files)
        staged = successor/'staging'/BOOT_SELECTOR_UNIT
        require(all(p.resolve(strict=True) == p and p.stat().st_uid == os.getuid() and
                    stat.S_IMODE(p.stat().st_mode) == 0o700 for p in (successor, staged.parent)) and
                all(p.is_file() and p.resolve(strict=True) == p and p.stat().st_uid == os.getuid() and
                    stat.S_IMODE(p.stat().st_mode) == 0o400
                    for p in (staged, *(staged.parent/n for n in files))), 'unsealed 256K stage')
        prev_boot, selector = selector, load(successor/'release.json')['boot_selector']
        require(digest(staged) == 'e10b19384881a236732b6e487402b3dba287378e8f47ff5009b90d4a7333bece' and selector == {
            'before_sha256': prev_boot['sha256'], 'sha256': digest(staged)}, 'invalid 256K selector successor')
        parent = sglang_evidence.BASE/'picker-qwen4-boot-256k-v1'/'release.json'
        require(digest(parent) == 'c8d1c61f1c535ec5d0cce08a3ae82b5a3b4896cea9f241c2606781658001874b', 'unexpected 256K boot predecessor')
        successor = sglang_evidence.BASE/'picker-qwen4-metrics-v1'
        files = ('picker_local_native.py', 'quality-runtime.py')
        installed = picker_release_rows(installed, parent, successor, files)
        staged = successor/'staging'/BOOT_SELECTOR_UNIT
        require(all(p.resolve(strict=True) == p and p.stat().st_uid == os.getuid() and
                    stat.S_IMODE(p.stat().st_mode) == 0o700 for p in (successor, staged.parent)) and
                all(p.is_file() and p.resolve(strict=True) == p and p.stat().st_uid == os.getuid() and
                    stat.S_IMODE(p.stat().st_mode) == 0o400
                    for p in (staged, *(staged.parent/n for n in files))), 'unsealed 256K stage')
        prev_boot, selector = selector, load(successor/'release.json')['boot_selector']
        require(digest(staged) == 'e10b19384881a236732b6e487402b3dba287378e8f47ff5009b90d4a7333bece' and selector == {
            'before_sha256': prev_boot['sha256'], 'sha256': digest(staged)}, 'invalid 256K selector successor')
        parent = sglang_evidence.BASE/'picker-qwen4-metrics-v1'/'release.json'
        require(digest(parent) == '8dbf502e2a0931b3ce7547ca3b204266237802d1922bbe129859143d1f10d9e8', 'unexpected 256K boot predecessor')
        successor = sglang_evidence.BASE/'picker-glimmer-v1'
        files = ('context-router.py', 'picker-local.py', 'picker.html', 'picker_library.py', 'picker_local_native.py', 'quality-runtime.py')
        installed = picker_release_rows(installed, parent, successor, files)
        staged = successor/'staging'/BOOT_SELECTOR_UNIT
        require(all(p.resolve(strict=True) == p and p.stat().st_uid == os.getuid() and
                    stat.S_IMODE(p.stat().st_mode) == 0o700 for p in (successor, staged.parent)) and
                all(p.is_file() and p.resolve(strict=True) == p and p.stat().st_uid == os.getuid() and
                    stat.S_IMODE(p.stat().st_mode) == 0o400
                    for p in (staged, *(staged.parent/n for n in files))), 'unsealed 256K stage')
        prev_boot, selector = selector, load(successor/'release.json')['boot_selector']
        require(digest(staged) == '72a684d6c6cb6293b58d7b5689dd720f5edd5f5a5177c94d3494c9a89c4469cc' and selector == {
            'before_sha256': prev_boot['sha256'], 'sha256': digest(staged)}, 'invalid 256K selector successor')
        for directory in (SOURCE/'systemd', APP/'systemd', UNITS):
            installed.append(dict(path=str(directory/BOOT_SELECTOR_UNIT), mode=0o644, sha256=selector['sha256']))
    expected = set()
    for item in installed:
        p = Path(item['path']); require(p.resolve(strict=True) == p and p.is_file() and digest(p) == item['sha256'] and
                stat.S_IMODE(p.stat().st_mode) == item['mode'] and p not in expected, 'deployed picker drift: ' + str(p)); expected.add(p)
    scripts = ('quality-runtime.py', 'quality_native_evidence.py', 'quality-native-eval.py', 'quality_sglang_evidence.py',
               'quality-sglang-launch-v1.py', 'switch-engine.sh',
               'context-router.py', 'switch-context.sh', 'switch-model.sh', 'ui-overlays/context-profile.js',
               'handoff_resources.py', 'picker_paging.py')
    required = {tree / 'scripts' / name for tree in (SOURCE, APP) for name in scripts}
    required.update(tree / 'systemd' / SGLANG_UNIT for tree in (SOURCE, APP))
    required.update((UNITS / SGLANG_UNIT, APP / '.ui-llama/infer-context-profile.js'))
    if extended:
        required.update((UNITS/IQ3_UNIT, SOURCE/'systemd'/IQ3_UNIT, APP/'systemd'/IQ3_UNIT))
        required.update(directory / BOOT_SELECTOR_UNIT for directory in (SOURCE/'systemd', APP/'systemd', UNITS))
        required.update(tree/'scripts'/name for tree in (APP, SOURCE) for name in PICKER_LOCAL_FILES)
    require(required == expected, 'incomplete or unexpected picker deployment')
    return expected


def picker_originals(root, installed):
    # Keep only the reviewed picker and its SC4 config. Undo launch history, native
    # presets and the daily test's env edits; fail rather than discard other edits.
    mutable = {FALLBACK_CONFIG, FALLBACK_PRESET, CONFIG / 'profiles/launch-qwen3-8-flash-q2_0-128k.json',
               STATE / 'launch/qwen3-8-flash-q2_0-128k.tune.json', CONFIG / 'presets/history.jsonl', APP / 'infer-server.env'}
    for row in load(root / 'snapshot.json')['files']:
        path = Path(row['path'])
        if path in installed | {SGLANG_CONFIG, SGLANG_CAMPAIGN_POINTER, APP / '.engine-state'}:
            continue
        require(not path.is_symlink(), 'unexpected symlink in fallback inputs')
        if path.exists() == row['exists'] and (not path.exists() or digest(path) == row['sha256'] and stat.S_IMODE(path.stat().st_mode) == row['mode']):
            continue
        require(path in mutable, 'unexpected change outside deployment: ' + str(path))
        if row['exists']:
            saved = Path(row['saved_path']); require(saved.resolve().is_relative_to(root) and digest(saved) == row['sha256'], 'lost fallback snapshot')
            atomic(path, saved.read_bytes(), row['mode'])
        else:
            path.unlink()
    require((APP / '.engine-state').read_text().splitlines()[:2] == ['ENGINE=strata', 'STRATA_PRESET=Qwen3.8-Flash-Q2_0-128K'], 'persisted picker selection is not Q2')


def picker_pointer(root):
    current = state(root)
    require(not SGLANG_CAMPAIGN_POINTER.is_symlink() and SGLANG_CAMPAIGN_POINTER.is_file() and
            load(SGLANG_CAMPAIGN_POINTER) == {'run_root': str(root), 'campaign_id': current['campaign_id']} and
            digest(SGLANG_CAMPAIGN_POINTER) == current['production_campaign_pointer_sha256'], 'armed campaign pointer lost or stale')


def iq3_preset_key():
    # Strata refreshes launch history on use. Check the actual launch settings,
    # not timestamps, and take the credential from the accepted LAN config.
    preset = load(IQ3_PRESET)
    expected = {'schema': 'strata.launch/1', 'name': IQ3_NAME, 'family': 'qwen',
                'model': 'IQ3_XXS', 'model_path': None, 'data_dir': os.environ['INFER_DATA_DIR'],
                'context': 131072, 'parallel': 3, 'kv': 'int8', 'vision': 'gpu',
                'access': 'lan', 'port': 8080, 'tune': 'skip', 'tuned_preset': None,
                'gpus': None, 'extra': {'--mmap-experts': 'off', '--resident-experts': 'on',
                                        '--vram-reserve-mib': '1280'}}
    require(all(preset.get(k) == v for k, v in expected.items()), 'stock IQ3 launch preset changed')
    key = load(SGLANG_CONFIG)['api_key']
    require(isinstance(key, str) and key and key == preset.get('api_key') == load(FALLBACK_CONFIG).get('api_key'),
            'stock IQ3 LAN credential differs')
    return key


def iq3_config():
    config = load(IQ3_CONFIG)
    require(config.get('model_name') == IQ3_MODEL and config.get('port') == 8080
            and config.get('host') == '0.0.0.0' and config.get('api_key') == iq3_preset_key()
            and flag_value(config['args'], '--max-context') == '131072', 'wrong live IQ3 launch configuration')
    return config


def iq3_unit_static():
    fields = ('LoadState', 'UnitFileState', 'FragmentPath', 'DropInPaths', 'WantedBy', 'RequiredBy', 'UpheldBy')
    info = systemctl('show', IQ3_UNIT, '--all', '--property=' + ','.join(fields)).stdout
    values = dict(line.split('=', 1) for line in info.splitlines() if '=' in line)
    require(values == dict(zip(fields, ('loaded', 'static', str(UNITS / IQ3_UNIT), '', '', '', ''))),
            'IQ3 unit is not exclusively picker-operated')


def iq3_bootstrap():
    # A bare systemctl start must never bypass the outgoing/settle gates. The
    # caller lives in a separate service, so bind it to the initiating shell,
    # its live monitor, and a single-use permit from the completed barrier.
    rt = sys.modules[__name__]
    info = unit_info(IQ3_UNIT)
    invocation = os.environ.get('INVOCATION_ID', '')
    require(re.fullmatch('[0-9a-f]{32}', invocation) and info.get('InvocationID') == invocation
            and info.get('ActiveState') == 'activating' and info.get('MainPID') == str(os.getpid()),
            'IQ3 bootstrap not in the starting service')
    require(state(picker_authority('iq3'))['mode'] == 'committed', 'IQ3 bootstrap not admitted')
    permits = list((Path('/run/user') / str(os.getuid())).glob('stock-picker-*/iq3-admission.json'))
    require(len(permits) == 1, 'missing or ambiguous IQ3 release permit')
    permit = permits[0]; tx = permit.parent
    picker_tx_path(tx)
    saved = load(permit)
    owner = saved['owner']
    require(alive(owner), 'IQ3 switch owner lost')
    handoff.assert_switch_lease(rt, owner_pid=owner['pid'])
    beat = handoff.transaction_live(rt, tx, owner=owner)
    require(beat['target'] == 'iq3' and beat['observer'] == saved['observer']
            and saved['transaction'] == tx.name and not (tx / 'finish').exists(), 'wrong IQ3 bootstrap monitor')
    key = iq3_preset_key()
    permit.unlink()
    save(tx / 'iq3-launch.json', {'invocation': invocation, 'monotonic': time.monotonic()})
    cli = BUNDLE / 'bin/strata'
    os.execve(cli, [str(cli), 'launch', '--preset', IQ3_NAME, '--no-tui', '--yes',
                    '--api-key-env', 'STRATA_API_KEY'], dict(os.environ, STRATA_API_KEY=key))


def is_local_target(target):
    if target in STOCK_TARGETS:
        return False
    # Archived stock controllers have no local catalog and do not need one.
    from picker_library import LOCAL_MODELS
    require(target in LOCAL_MODELS, 'unrecognized local picker target')
    return True


def selected_local_state(tx=None):
    selected = strict_pairs([line.split('=', 1) for line in (APP / '.engine-state').read_text().splitlines()])
    require(selected.get('ENGINE') == 'local' and is_local_target(selected['STRATA_PRESET']) and
            selected.get('LOCAL_BOOT_ID') == boot_id() and
            re.fullmatch('stock-picker-[A-Za-z0-9]{8}', selected.get('LOCAL_TRANSACTION', '')),
            'local service differs from selected transaction')
    if tx is not None:
        require(selected['LOCAL_TRANSACTION'] == tx.name and 'LOCAL_INVOCATION' not in selected,
                'wrong or already committed local transaction')
    return selected


def local_idle(model_id):
    result = command([sys.executable, '-B', APP / 'scripts/picker-local.py', 'idle', model_id],
                     timeout=12, check=False)
    require(result.returncode == 0, 'local workload active or idle proof unavailable')


def picker_authority(target):
    # Config retains a link to the owner-private terminal acceptance archive, not
    # to a process, lease, timer or reusable "armed" pointer.
    config = load(SGLANG_CONFIG); root = Path(config['quality_campaign_run_root'])
    require(root.is_absolute() and root.resolve(strict=True) == root and root.is_relative_to(sglang_evidence.BASE) and
            root.stat().st_uid == os.getuid() and root.stat().st_mode & 0o077 == 0, 'invalid stock acceptance archive')
    current = state(root)
    local = is_local_target(target)
    if current['mode'] == 'armed':
        require(target != 'iq3' and not local, 'target is not admitted by the legacy armed controller')
        armed(root); picker_pointer(root)
    else:
        require(current['mode'] == 'committed' and not SGLANG_CAMPAIGN_POINTER.exists() and not SGLANG_CAMPAIGN_POINTER.is_symlink() and
                current.get('picker_policy') == 'q2-boot-stock-sc4-bounded-v1' and current.get('picker_config_sha256') == digest(SGLANG_CONFIG) and
                current.get('picker_final_sha256') == digest(root / 'final-proof.json') and current.get('picker_install_sha256') == digest(root / 'integration-gates.json') and
                current.get('picker_boot_sha256') == digest(root / 'boot-targets.json'), 'no retained stock picker qualification')
        require(load(root / 'picker-disarm.json') == {'campaign_id': current['campaign_id'], 'final_sha256': current['picker_final_sha256'],
                'disarmed': True}, 'stock campaign cleanup unproven')
        picker_deployed(root)
        picker_boot(root, guarded_default=root == sglang_evidence.BASE/'picker-qual-bounded-v2/public-acceptance')
        iq3_unit_static()
    if target == 'iq3':
        iq3_preset_key()
    if target == 'sglang':
        picker_stock(sglang_evidence.production_config(SGLANG_CONFIG))
    return root


def transaction_sampler(rt, tx, target, root):
    audit = root / 'retained-switches' / tx.name
    audit.mkdir(mode=0o700, parents=True)
    owner = identity(os.getppid())
    binding = {'observer': identity(os.getpid()), 'owner': owner, 'target': target, 'transaction': tx.name,
               'policy': picker_paging.POLICY_ID, 'policy_sha256': picker_paging.POLICY_DIGEST,
               'page_size': os.sysconf('SC_PAGE_SIZE')}
    local = is_local_target(target)
    base = previous = policy = iq3_logs = None
    sequence = 0
    beat = None
    try:
        selection_ns = int(os.environ['PICKER_SELECTION_NS'])
        require(0 < selection_ns <= time.monotonic_ns(), 'invalid switch initiation timestamp')
        budget_s = 180 if target in ('q2', 'sglang') else 540 if local else 900
        binding.update(selection_ns=selection_ns, deadline_ns=selection_ns + budget_s * 1_000_000_000)
        while True:
            tick = time.monotonic()
            require(alive(owner), 'switch lease owner lost')
            finish = (tx / 'finish').exists()
            row = handoff.collect(rt, previous=previous, units=(LOCAL_UNIT,))
            previous = handoff.observation_state(row)
            point = dict(end_ns=row['end_ns'], boot=row['boot_id'],
                         **{key: row[key] for key in ('pswpin','pswpout','oom_kill')})
            if base is None:
                base = {key: row[key] for key in ('boot_id','pswpin','pswpout','oom_kill','mem_available_bytes','gpu_free_mib')}
                policy = picker_paging.Paging(binding['page_size'], point, max_gap_ns=3_000_000_000)
                save(tx / 'baseline.json', base)
                verdict = {'violations': []}
            else:
                verdict = policy.observe(point)
            errors = handoff.violations(row, base, warmed=(tx / 'incoming.json').exists()) + verdict['violations']
            if target == 'iq3' or iq3_logs is not None or row['units'][IQ3_UNIT].get('ActiveState') == 'active':
                iq3_logs = handoff.native_windows(rt, iq3_logs, iq3=True)
                row['iq3_logs'] = iq3_logs
                if any(window['fatal_or_recovery'] for window in iq3_logs.values()):
                    errors.append('iq3_recovery_or_allocation_failure')
            observed_ns = time.monotonic_ns()
            if observed_ns > binding['deadline_ns']:
                errors.append('switch_deadline')
            if not 0 <= observed_ns - row['end_ns'] < 3_000_000_000:
                errors.append('stale_resource_observation')
            sequence += 1
            beat = dict(binding, seq=sequence, monotonic=row['monotonic'], passed=not errors, errors=errors, paging=verdict)
            append(audit / 'observations.jsonl', dict(row, receipt=beat))
            require(not errors, 'retained switch resource failure')
            save(tx / 'heartbeat.json', beat)
            if finish:
                require(not (tx / 'aborted').exists(), 'switch command did not complete')
                incoming = load(tx / 'incoming.json')
                unit = LOCAL_UNIT if local else PICKER_TARGET_UNITS.get(target)
                if local:
                    require(handoff.local_owner(rt, row) == incoming['invocation'] and
                            selected_local_state(tx)['STRATA_PRESET'] == target, 'local selection lost at terminal sample')
                if unit:
                    require(row['units'][unit].get('ActiveState') == 'active'
                            and row['units'][unit].get('InvocationID') == incoming['invocation'],
                            'incoming generation lost at terminal sample')
                save(audit / 'terminal.json', dict(beat, incoming=incoming))
                if local:
                    atomic(tx / 'accepted-invocation', incoming['invocation'] + '\n')
                return beat
            time.sleep(max(0, tick + 1 - time.monotonic()))
    except BaseException as exc:
        record = dict(binding, passed=False, seq=sequence, diagnostic=guard_diagnostic(exc, 'retained_switch'))
        if beat is not None:
            record['last_receipt'] = beat
        aborted = tx / 'aborted'
        if aborted.exists():
            phase = aborted.read_text().strip()
            if re.fullmatch('[a-z_]{1,40}', phase):
                record['phase'] = phase
        if (tx / 'operation-failure.json').exists():
            record['operation_failure'] = load(tx / 'operation-failure.json')
        save(audit / 'terminal.json', record)
        if alive(owner):
            save(tx / 'failure.json', record)
        else:
            shutil.rmtree(tx)
        raise


def picker_tx_path(tx):
    require(tx.resolve(strict=True) == tx and tx.parent == Path('/run/user') / str(os.getuid()) and tx.name.startswith('stock-picker-') and
            tx.is_dir() and tx.stat().st_uid == os.getuid() and stat.S_IMODE(tx.stat().st_mode) == 0o700, 'invalid transient picker scope')


def picker_standalone(operation, tx, target):
    # The shell creates this private, per-switch directory. No immutable campaign
    # or old baseline is reused for everyday (unsupervised) operator selections.
    rt = sys.modules[__name__]; handoff.assert_switch_lease(rt, retained=True)
    picker_tx_path(tx)
    root = picker_authority(target); require(state(root)['mode'] == 'committed', 'missing pointer while campaign is active')
    local = is_local_target(target)
    require(local == (tx / 'local-target').is_file(), 'local command does not match transaction target')
    if operation == 'picker-monitor':
        return transaction_sampler(rt, tx, target, root)
    try:
        return picker_operation(rt, operation, root, tx, target, local)
    except Exception as exc:
        save(tx / 'operation-failure.json', guard_diagnostic(exc, operation))
        raise


def picker_operation(rt, operation, root, tx, target, local):
    require(handoff.transaction_live(rt, tx)['target'] == target, 'retained transaction target changed')
    if operation == 'picker-outgoing':
        if local:
            result = command([sys.executable, '-B', APP / 'scripts/picker-local.py', 'preflight', target],
                             timeout=30, check=False)
            require(result.returncode == 0, 'local model preflight failed; outgoing engine retained')
        base = load(tx / 'baseline.json')
        handoff.outgoing(rt, tx, baseline=base, fallback=FALLBACK_CONFIG, retained_root=root)
        handoff.transaction_live(rt, tx)
    elif operation == 'picker-settle':
        handoff.barrier(rt, tx, baseline=load(tx / 'baseline.json'))
        if target == 'iq3':
            beat = handoff.transaction_live(rt, tx)
            require(beat['target'] == target, 'wrong settled transaction target')
            save(tx / 'iq3-admission.json', {k: beat[k] for k in ('owner', 'observer', 'transaction')})
        elif local:
            beat = handoff.transaction_live(rt, tx)
            require(beat['target'] == target, 'wrong settled local target')
            save(tx / 'local-target', {'model_id': target, 'released': time.monotonic()})
            save(tx / 'local-admission.json', {k: beat[k] for k in ('target', 'owner', 'observer', 'transaction')})
    else:
        row = handoff.collect(rt, units=(LOCAL_UNIT,)); base = load(tx / 'baseline.json')
        require(not handoff.violations(row, base, warmed=True), 'resource violation after picker switch')
        groups = handoff.engine_groups(rt,row)
        require(set(row['listeners']) == {'8080'} and row['gpu_pids'] and groups, 'incoming GPU/listener evidence absent')
        incoming = {}
        if target == 'sglang':
            group = row['units'][SGLANG_UNIT].get('ControlGroup'); require(set(groups) == {group}, 'incoming stock ownership differs')
            invocation = row['units'][SGLANG_UNIT].get('InvocationID', '')
            require(re.fullmatch(r'[0-9a-f]{32}', invocation), 'invalid incoming stock invocation')
            incoming = load(root / 'retained-ready' / (invocation + '.json'))
            require(incoming['boot_id'] == boot_id() and incoming['invocation'] == invocation and incoming['passed']
                    and incoming['model_id'] == sglang_evidence.MODEL and incoming['warmup_performed']
                    and incoming['answer'] == '42' and incoming['finish_reason'] == 'stop'
                    and load(tx / 'outgoing-worker-groups.json')['observed'] <= incoming['start'] <= incoming['end'] <= row['monotonic'],
                    'stock warm answer not from this transition')
        if target == 'q2':
            require((APP / '.engine-state').read_text().splitlines()[:2] == ['ENGINE=strata', 'STRATA_PRESET=Qwen3.8-Flash-Q2_0-128K'], 'wrong Q2 selection')
            incoming = handoff.q2_ready(rt, load(FALLBACK_CONFIG))
        if target == 'iq3':
            require((APP / '.engine-state').read_text().splitlines()[:2] == ['ENGINE=strata', 'STRATA_PRESET=' + IQ3_NAME], 'wrong IQ3 selection')
            launch = load(tx / 'iq3-launch.json')
            require(launch['invocation'] == row['units'][IQ3_UNIT].get('InvocationID') and
                    load(tx / 'outgoing-worker-groups.json')['observed'] <= launch['monotonic'] <= row['monotonic'],
                    'IQ3 did not start in this transaction')
            incoming = handoff.native_ready(rt, iq3_config(), IQ3_UNIT)
        if local:
            require(selected_local_state(tx)['STRATA_PRESET'] == target, 'wrong local selection')
            invocation = handoff.local_owner(rt, row)
            launch = {'invocation': invocation, 'model_id': target, 'boot_id': row['boot_id']}
            require(load(root / 'retained-switches' / tx.name / 'local-launched.json') == launch,
                    'local start receipt does not match the live generation')
            release = load(tx / 'local-target')
            incoming = load(tx / 'local-ready.json')
            outgoing = load(tx / 'outgoing-worker-groups.json')
            started = int(row['units'][LOCAL_UNIT]['ExecMainStartTimestampMonotonic']) / 1_000_000
            require(incoming.get('passed') is True and incoming['model_id'] == target and
                    incoming['boot_id'] == row['boot_id'] and incoming['invocation'] == invocation and
                    outgoing['invocations'].get(LOCAL_UNIT) != invocation and
                    release['model_id'] == target and outgoing['observed'] <= release['released'] <=
                    incoming['start'] <= started <= incoming['end'] <= row['monotonic'] and
                    incoming['answer'] == '42' and incoming['finish_reason'] == 'stop',
                    'local authenticated warm answer not from the selected generation')
        after = handoff.collect(rt, units=(LOCAL_UNIT,))
        unit = LOCAL_UNIT if local else PICKER_TARGET_UNITS.get(target)
        if local:
            require(handoff.local_owner(rt, after) == incoming['invocation'], 'local ownership lost after readiness')
        if unit:
            invocation = row['units'][unit].get('InvocationID')
            require(invocation and incoming.get('invocation') == invocation and after['units'][unit].get('InvocationID') == invocation and
                    after['units'][unit].get('ActiveState') == 'active', 'incoming invocation lost')
        require(not handoff.violations(after, base, warmed=True), 'post-readiness resource violation')
        handoff.transaction_live(rt, tx)
        save(tx / 'incoming.json', incoming)
    return {'passed': True, 'operation': operation}


def picker_host_gate(initial, host, beat, tick, failed):
    require(not failed and 0 <= tick - beat['monotonic'] < 5, 'whole-host watcher failed or stale')
    require(host['oom_kill'] == initial['oom_kill'] and all(host[k] >= initial[k] for k in ('pswpin','pswpout')),
            'whole-host OOM or counter reset')
    require(host['mem_available_bytes'] >= 8 * GIB, 'whole-host RAM floor')


def picker_whole_host(root):
    top = root.parent; watcher = top / 'swapwatch'
    beat = picker_paging.require_fresh(top); ready = load(watcher / 'ready.json')
    owner = state(root)['owner']; watcher_id = identity(beat['pid'])
    require(beat['boot'] == ready['boot'] == owner['boot_id'] == watcher_id['boot_id'] and
            ready['owner']['pid'] == owner['pid'] and ready['owner']['start_ticks'] == owner['starttime'] and
            ready['pid'] == watcher_id['pid'] and watcher_id['pid'] != owner['pid'] and
            not (watcher / 'finish').exists() and not (watcher / 'clean.json').exists(), 'whole-host watcher identity lost or stopped')
    vm = dict(line.split() for line in Path('/proc/vmstat').read_text().splitlines())
    mem = next(line.split() for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
    require(mem[2] == 'kB', 'unexpected available memory unit')
    host = {key: int(vm[key]) for key in ('oom_kill','pswpout','pswpin')}; host['mem_available_bytes'] = int(mem[1]) * 1024
    initial = ready['baseline']
    # Require a completed policy interval covering the locked raw-counter read.
    read_end = time.monotonic_ns()
    while beat['coverage_end_ns'] < read_end:
        require(time.monotonic_ns() - read_end < 2_500_000_000, 'final watcher coverage stalled')
        time.sleep(.05)
        beat = picker_paging.require_fresh(top)
    picker_host_gate(initial, host, beat, time.monotonic(), os.path.lexists(watcher / 'failure.json'))
    return {'watcher': watcher_id, 'heartbeat_seq': beat['seq'], 'host': host,
            'baseline_sha256': digest(watcher / 'baseline.json')}


def picker_disarm(root):
    current = state(root); require(current.get('picker_policy') == 'q2-boot-stock-sc4-bounded-v1', 'not a retained picker campaign')
    disarm(root)
    timer = current['watchdog_timer']
    require(not (UNITS / timer).exists() and not (UNITS / current['watchdog_service']).exists() and
            unit_info(timer).get('ActiveState') == 'inactive' and not alive(current.get('supervisor') or {}) and
            not alive(current.get('resource_sampler')) and
            not SGLANG_CAMPAIGN_POINTER.exists() and not SGLANG_CAMPAIGN_POINTER.is_symlink(), 'stock campaign was not disarmed')
    require(not (UNITS / 'timers.target.wants' / timer).is_symlink(), 'watchdog boot link remains')
    save(root / 'picker-disarm.json', {'campaign_id': current['campaign_id'], 'final_sha256': current['picker_final_sha256'], 'disarmed': True})
    return {'mode': 'committed', 'model_id': sglang_evidence.MODEL, 'boot_unit': FALLBACK_UNIT, 'disarmed': True}


@leased_production
def commit(root):
    if state(root)['mode'] == 'committed':
        return picker_disarm(root)
    armed(root)
    final_proof = gates(root, 'final-proof.json', FINAL_GATES)
    decision = load(root / 'deployment-decision.json')
    sglang_evidence.configure_evidence()
    require(decision.get('passed') is True and decision['candidate_id'] == 'sglang-dense-sc4'
            and decision['model_id'] == sglang_evidence.MODEL
            and decision['runtime_config_sha256'] == digest(sglang_evidence.FINAL / 'runtime-config.json'),
            'missing independent decision for exact original SC4')
    for key in ('independent_final', 'ranking', 'rehearsal'):
        require(load(freeze_path(root, decision[key])).get('passed') is True, 'failed ' + key)
    descriptor = production_descriptor(root)
    selected_unit = descriptor['unit']
    config_path = Path(descriptor['config'])
    require(final_proof.get('production_config_sha256') == digest(config_path), 'final production proof has a different configuration')
    selected, config, score, baseline = validate_selection(root, root / 'selection.json')
    require(descriptor == sglang_evidence.DESCRIPTOR and decision.get('boot_policy') == 'retain-original-q2', 'opt-in stock decision required')
    picker_pointer(root); picker_boot(root, running=True)
    require(not snapshot_entry(root, SGLANG_CAMPAIGN_POINTER)['exists'], 'original pointer was not absent')
    handoff.guard_live(sys.modules[__name__], root)
    installed = picker_deployed(root); picker_originals(root, installed)
    production = sglang_evidence.production_config(config_path)
    require(production['quality_campaign_run_root'] == str(root) and production['api_key'] == saved_config(root)['api_key'], 'wrong stock config binding')
    picker_stock(production)
    q2 = handoff.q2_ready(sys.modules[__name__], saved_config(root))
    require(q2['invocation'] == load(root / 'q2-ready.json')['invocation'] and state(root)['expected_engine'] == 'strata' and state(root).get('transition') is None, 'retention requires accepted live Q2 invocation')
    save(root / 'retained-q2-ready.json', q2)
    with production_guard_lock(root):
        if descriptor['engine'] == 'sglang':
            require(not (root / 'production-guard-failure.json').exists(), 'independent production guard recorded a failure')
            guard = load(root / 'production-guard.json')
            require(0 <= time.monotonic() - guard['last_sample_monotonic'] < 3,
                    'production resource guard lacks a fresh precommit observation')
            guarded_sample_locked(root)
        with locked(root):
            armed(root)
            picker_pointer(root)
            whole_host = picker_whole_host(root)
            require(0 <= time.monotonic() - load(root / 'production-guard.json')['last_sample_monotonic'] < 3,
                    'final resource observation expired before commitment')
            SGLANG_CAMPAIGN_POINTER.unlink()
            # The exclusive lease and guard lock cover unlink + terminal state.
            # Failure before terminal commit remains rollback-eligible.
            update(root, mode='committed', committed_at=now(), transition=None, production_expected=False, final_whole_host=whole_host,
                   picker_policy='q2-boot-stock-sc4-bounded-v1', picker_config_sha256=digest(config_path),
                   picker_final_sha256=digest(root / 'final-proof.json'), picker_install_sha256=digest(root / 'integration-gates.json'),
                   picker_boot_sha256=digest(root / 'boot-targets.json'))
    return picker_disarm(root)


def transition(root, kind, seconds):
    require(kind in ('quality-to-q2', 'quality-to-coder', 'quality-to-infer', 'quality-restart', 'quality-start'), 'unknown intentional transition')
    require(1 <= seconds <= 660, 'transition window out of bounds')
    handoff.outgoing(sys.modules[__name__], root)
    with production_guard_lock(root):
        with locked(root):
            armed(root)
            engine = {'quality-to-q2': 'strata', 'quality-to-coder': 'strata', 'quality-to-infer': 'infer'}.get(kind, 'sglang')
            update(root, expected_engine=engine, transition={'kind': kind, 'boot_id': boot_id(),
                   'outgoing_invocation': unit_info(SGLANG_UNIT).get('InvocationID'), 'until_monotonic': time.monotonic() + seconds})
    return {'registered': kind}


def launch_operation(root, options):
    """Persist command execution in a campaign cgroup across client disconnects."""
    supervisor = options.command == 'supervise'
    token = secrets.token_hex(8)
    result_path = root / 'operations' / (token + '.json')
    env = {'QUALITY_OPERATION_RESULT': str(result_path), 'HOME': str(HOME),
           'PATH': '/usr/bin:/bin', 'PYTHONDONTWRITEBYTECODE': '1'}
    kind = 'supervisor' if supervisor else ('restore' if options.command == 'restore' else 'operation')
    unit = register_start(root, kind, ['/usr/bin/python3', root / 'controller.py', *sys.argv[1:]],
                          log_path=root / 'operations' / (token + '.log'), env=env, lifecycle=not supervisor)
    if unit is None:
        # A prior request already owns (or is entering) rollback. Join its
        # durable state, never create another restorer unit or engine lease.
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            current = state(root)
            if current['mode'] == 'restored':
                return load(root / 'restore-proof.json')
            if current['mode'] == 'restoring' and alive(current.get('restorer')):
                return {'mode': 'restoring', 'owner': current['restorer']}
            time.sleep(0.2)
        raise Blocked('existing restoration did not publish live ownership')
    if supervisor:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            current = state(root)
            if (alive(current.get('supervisor')) and unit_info(current['watchdog_timer']).get('ActiveState') == 'active' and
                    (current.get('production', {}).get('engine') != 'sglang' or alive(current.get('resource_sampler')))):
                return {'supervisor_unit': unit, 'supervisor': current['supervisor'], 'watchdog_timer': current['watchdog_timer'],
                        'resource_sampler': current.get('resource_sampler')}
            require(unit_info(unit).get('ActiveState') not in ('inactive', 'failed'), 'supervisor failed to arm; live fallback must remain untouched')
            time.sleep(0.2)
        raise Blocked('independent supervisor/watchdog did not arm')
    while True:
        info = unit_info(unit)
        if info.get('ActiveState') in ('inactive', 'failed') or info.get('SubState') == 'exited':
            break
        time.sleep(1)
    require(result_path.is_file(), 'operation was interrupted; inspect campaign restoration and private operation log')
    result = load(result_path)
    stop_unit(root, unit)
    require(result.get('ok') is True, result.get('error', 'operation failed'))
    return result.get('result')


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest='command', required=True)
    for name in ('snapshot', 'supervise', 'resource-sampler', 'watchdog', 'commit', 'prepare', 'run', 'restore', 'recover-row', 'rehearse', 'settle', 'q2-ready', 'transition', 'import-native', 'admit-sglang'):
        sub = subs.add_parser(name)
        sub.add_argument('--run-root', required=True)
        if name == 'snapshot':
            sub.add_argument('--production-engine', choices=('strata', 'sglang'), default='strata')
            sub.add_argument('--affected-file', action='append', default=[])
        if name == 'supervise':
            sub.add_argument('--owner-pid', type=int, required=True)
        if name in ('prepare', 'run'):
            sub.add_argument('--candidate', required=True)
        if name == 'run':
            sub.add_argument('--row', required=True)
            sub.add_argument('--suite', required=True)
            sub.add_argument('--phase', choices=('qualify', 'screen', 'pair', 'final'), default='qualify')
            sub.add_argument('--round', type=int)
            sub.add_argument('--imported-baseline', action='store_true')
        if name == 'import-native':
            sub.add_argument('--specification', required=True)
        if name == 'rehearse':
            sub.add_argument('--selection', required=True)
        if name == 'transition':
            group = sub.add_mutually_exclusive_group(required=True)
            group.add_argument('--kind')
            group.add_argument('--target', choices=('sglang', 'strata', 'infer'))
            sub.add_argument('--seconds', type=int, default=660)
    sub = subs.add_parser('mark-ready')
    sub.add_argument('--config', required=True)
    sub.add_argument('--state-file', default=os.environ.get('ENGINE_STATE_FILE', str(APP / '.engine-state')))
    subs.add_parser('iq3-bootstrap')
    for name in ('picker-monitor', 'picker-outgoing', 'picker-settle', 'picker-incoming'):
        sub = subs.add_parser(name); sub.add_argument('--tx', type=Path, required=True); sub.add_argument('--target', required=True)
    for name in ('sglang-preflight', 'sglang-validate-config'):
        sub = subs.add_parser(name)
        sub.add_argument('--config', required=True)
    return cli


def main():
    os.umask(0o077)
    options = parser().parse_args()
    try:
        if options.command == 'mark-ready':
            result = mark_ready(options.config, options.state_file)
        elif options.command == 'iq3-bootstrap':
            iq3_bootstrap()
        elif options.command in ('picker-monitor', 'picker-outgoing', 'picker-settle', 'picker-incoming'):
            result = picker_standalone(options.command, options.tx, options.target)
        elif options.command in ('sglang-preflight', 'sglang-validate-config'):
            require(Path(options.config) == SGLANG_CONFIG, 'not canonical stock config')
            picker_authority('sglang')
            config = sglang_evidence.production_config(options.config)
            result = (sglang_evidence.ready(sys.modules[__name__], config, timeout=10)
                      if options.command == 'sglang-preflight' else {'passed': True, 'engine': 'sglang'})
        else:
            root = root_path(options.run_root)
            wrapped = ('supervise', 'prepare', 'run', 'recover-row', 'rehearse', 'commit', 'restore', 'import-native')
            terminal_command = options.command in ('restore', 'commit') and state(root)['mode'] in TERMINAL
            if options.command in wrapped and not terminal_command and os.environ.get('QUALITY_OPERATION_ENTRY') != state(root)['campaign_id']:
                result = launch_operation(root, options)
                if result is not None:
                    print(json.dumps(result, sort_keys=True, allow_nan=False))
                return 0
            if options.command == 'snapshot':
                result = snapshot(root, options.production_engine, options.affected_file)
                if options.production_engine == 'sglang':
                    with locked(root):
                        update(root, rehearsal_snapshot=True)
            elif options.command == 'settle':
                result = handoff.barrier(sys.modules[__name__], root)
            elif options.command == 'q2-ready':
                handoff.guard_live(sys.modules[__name__], root)
                result = handoff.q2_ready(sys.modules[__name__], saved_config(root))
                save(root / 'q2-ready.json', result)
                append(root / 'q2-ready-history.jsonl', result)
                with locked(root):
                    armed(root)
                    update(root, transition=None, expected_engine='strata', production_invocation=result['invocation'])
            elif options.command == 'admit-sglang':
                armed(root)
                require(production_descriptor(root) == sglang_evidence.DESCRIPTOR, 'SGLang admission needs selected descriptor')
                result = sglang_evidence.admission(sys.modules[__name__], root)
                save(root / 'sglang-admission.json', result)
            elif options.command == 'supervise':
                result = supervise(root, options.owner_pid)
            elif options.command == 'resource-sampler':
                result = resource_sampler(root)
            elif options.command == 'watchdog':
                result = watchdog(root)
            elif options.command == 'restore':
                result = restore(root)
            elif options.command == 'recover-row':
                result = recover_row(root)
            elif options.command == 'commit':
                try:
                    result = commit(root)
                except Exception:
                    if state(root)['mode'] == 'armed':
                        restore(root, reason='final production acceptance failed')
                    raise
            elif options.command == 'prepare':
                result = prepare(root, options.candidate)
            elif options.command == 'import-native':
                result = native_evidence.import_comparisons(sys.modules[__name__], root, options.specification)
            elif options.command == 'run':
                try:
                    result = run_row(root, options)
                except Exception:
                    if state(root)['mode'] == 'armed' and state(root).get('production_interrupted'):
                        recover_row(root)
                    raise
            elif options.command == 'rehearse':
                try:
                    result = promote(root, options.selection, rehearsal=True)
                except Exception:
                    if state(root)['mode'] == 'armed':
                        restore(root, reason='promotion validation or startup failed')
                    raise
            elif options.command == 'transition':
                kind = options.kind or {'sglang': 'quality-start', 'strata': 'quality-to-q2', 'infer': 'quality-to-infer'}[options.target]
                result = transition(root, kind, options.seconds)
        if os.environ.get('QUALITY_OPERATION_RESULT'):
            save(os.environ['QUALITY_OPERATION_RESULT'], {'ok': True, 'result': result})
        if result is not None:
            print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 0
    except (Blocked, OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        if options.command.startswith('picker-'):
            failure = {'passed': False, 'diagnostic': guard_diagnostic(exc, options.command)}
            if os.environ.get('QUALITY_OPERATION_RESULT'):
                save(os.environ['QUALITY_OPERATION_RESULT'], failure)
            print(json.dumps(failure), file=sys.stderr)
            return 1
        if os.environ.get('QUALITY_OPERATION_RESULT'):
            save(os.environ['QUALITY_OPERATION_RESULT'], {'ok': False, 'error': str(exc), 'kind': type(exc).__name__})
        print(json.dumps({'passed': False, 'error': str(exc), 'kind': type(exc).__name__}), file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
