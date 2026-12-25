#!/usr/bin/env python3
"""Production launcher v1, derived from reviewed diagnostic launch_runtime.py.
Preserves immutable image/model mounts, namespace and host-driver protections.
Only explicit authenticated public8080 operation is supported; no installer dependency.
"""
import sys
sys.dont_write_bytecode = True
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess

import hashlib
BASE = Path(os.environ['INFER_DATA_DIR']) / 'inference-skill-20261117'
WORK = BASE / 'runtime/oci-preparation'
IMAGE = 'ghcr.io/0xsero/sglang-exl3'
INDEX = 'sha256:c8922bd7256caf1b273af7ac49221e652be9e6072c1cdec4b959f506fd415d79'
CHILD = 'sha256:0edcbf6d8836321aa46b051bcc5b104fb8f482f1751ee52f916d5275adf05213'
GIB = 1024 ** 3
def fail(message):
    raise RuntimeError(message)


def owned(path, must_exist=False):
    path = Path(os.path.abspath(path))
    if not path.is_relative_to(BASE) or path == BASE:
        fail(f'Path outside dedicated data subtree: {path}')
    for part in [BASE, *reversed(path.parents), path]:
        if part == BASE or part.is_relative_to(BASE):
            if part.is_symlink():
                fail(f'Symlink in owned path: {part}')
            if part.exists() and part.stat().st_uid != os.getuid():
                fail(f'Path not owned by current user: {part}')
    if must_exist and not path.exists():
        fail(f'Missing path: {path}')
    return path


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def atomic(path, value):
    owned(path)
    temp = owned(path.with_name(path.name + '.new'))
    with open(temp, 'w', encoding='utf-8') as out:
        json.dump(value, out, indent=2, sort_keys=True)
        out.write('\n')
        out.flush()
        os.fsync(out.fileno())
    os.replace(temp, path)




DRIVER = re.compile(r'^(?:libcuda\.so(?:\..*)?|libnvidia-[A-Za-z0-9_-]+\.so(?:\..*)?)$')
DEVICE = re.compile(r'^/dev/(?:nvidia[0-9]+|nvidiactl|nvidia-uvm|nvidia-uvm-tools|nvidia-caps/nvidia-cap[0-9]+)$')
ENV_NAME = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')


def host_command(argv):
    return subprocess.run(argv, check=True, stdin=subprocess.DEVNULL, capture_output=True,
                          text=True, timeout=30, env={'PATH': '/usr/bin:/bin', 'LC_ALL': 'C'}).stdout


def container_path(root, value):
    """Resolve image symlinks within image root, never against host slash."""
    path = PurePosixPath(value)
    if not path.is_absolute():
        fail(f'Expected absolute image path: {value}')
    pending = list(path.parts[1:])
    resolved = []
    links = 0
    while pending:
        part = pending.pop(0)
        if part in ('', '.'):
            continue
        if part == '..':
            if resolved:
                resolved.pop()
            continue
        candidate = root.joinpath(*resolved, part)
        if candidate.is_symlink():
            links += 1
            if links > 40:
                fail(f'Image symlink loop: {value}')
            link = PurePosixPath(os.readlink(candidate))
            if link.is_absolute():
                resolved = []
                pending = list(link.parts[1:]) + pending
            else:
                pending = list(link.parts) + pending
        else:
            resolved.append(part)
    return root.joinpath(*resolved)


def driver_bindings(root):
    ldconfig = shutil.which('ldconfig', path='/usr/sbin:/sbin:/usr/bin:/bin')
    readelf = shutil.which('readelf', path='/usr/bin:/bin')
    if not ldconfig or not readelf:
        fail('GPU launch requires host ldconfig and readelf for dependency inspection')
    libraries = {}
    for line in host_command([ldconfig, '-p']).splitlines():
        match = re.match(r'\s*(\S+)\s+\([^)]*x86-64[^)]*\)\s+=>\s+(\S+)\s*$', line)
        if match and DRIVER.fullmatch(match[1]):
            name, filename = match.groups()
            path = Path(filename).resolve(strict=True)
            if not (path.is_relative_to('/usr/lib') or path.is_relative_to('/lib')) or not path.is_file():
                fail(f'Unexpected host driver library path: {path}')
            if name in libraries and libraries[name] != path:
                fail(f'Ambiguous host driver soname: {name}')
            libraries[name] = path
    for required in ('libcuda.so.1', 'libnvidia-ml.so.1', 'libnvidia-ptxjitcompiler.so.1'):
        if required not in libraries:
            fail(f'Missing host NVIDIA dependency: {required}')
    available = libraries
    libraries = {}
    pending = [name for name in available if re.fullmatch(
        r'(?:libcuda|libnvidia-(?:ml|ptxjitcompiler|nvvm|gpucomp|fatbinaryloader))\.so(?:\..*)?', name)]
    # Non-driver dependencies must come from the image, never host libc/libstdc++.
    # Check presence, not compatibility: CPU/GPU ABI smoke remains parent's gate.
    candidates = ['/lib/x86_64-linux-gnu', '/usr/lib/x86_64-linux-gnu', '/lib64',
                  '/usr/lib64', '/lib', '/usr/lib']
    evidence = []
    while pending:
        name = pending.pop()
        if name in libraries:
            continue
        path = available[name]
        libraries[name] = path
        header = host_command([readelf, '-h', str(path)])
        if 'ELF64' not in header or 'Advanced Micro Devices X86-64' not in header:
            fail(f'Host driver library is not amd64 ELF64: {path}')
        dynamic = host_command([readelf, '-d', str(path)])
        needs = re.findall(r'\(NEEDED\).*?\[([^\]]+)\]', dynamic)
        for need in needs:
            if need in available:
                pending.append(need)
                continue
            if not any(container_path(root, directory + '/' + need).is_file() for directory in candidates):
                fail(f'Image lacks dependency {need} needed by host driver {name}')
        evidence.append({'soname': name, 'host_path': str(path), 'needed': needs, 'sha256': digest(path)})
    return libraries, evidence


def option_value(command, name):
    values = []
    for i, item in enumerate(command):
        if item == name and i + 1 < len(command):
            values.append(command[i + 1])
        elif item.startswith(name + '='):
            values.append(item.split('=', 1)[1])
    return values


def launch(args):
    if os.geteuid() == 0:
        fail('Launcher must run unprivileged')
    os.umask(0o077)
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command or not command[0].startswith('/') or any('\x00' in item for item in command):
        fail('Provide an explicit absolute executable and argv after --')
    if not 1024 <= args.port <= 65535:
        fail('Port must be unprivileged and <=65535')
    if args.host_network:
        if args.port != 8080 or option_value(command, '--host') != ['0.0.0.0'] or option_value(command, '--port') != ['8080']:
            fail('Production host-network argv must contain exactly --host 0.0.0.0 and --port 8080')
    if bool(args.device) != args.gpu:
        fail('--gpu requires explicit --device entries; devices require --gpu')
    if len(args.device) != len(set(args.device)):
        fail('Duplicate device selection')
    bwrap = shutil.which('bwrap', path='/usr/bin:/bin')
    if not bwrap:
        fail('Host bwrap is required; no unsandboxed fallback')
    state = json.loads(owned(WORK / 'state.json', True).read_text())
    if (state.get('status'), state.get('image'), state.get('index_digest'), state.get('amd64_digest')) != ('ready', IMAGE, INDEX, CHILD):
        fail('Preparation state is not the completed pinned image')
    root = owned(Path(state['rootfs']), True)
    if not root.is_relative_to(WORK) or root.name != 'rootfs' or not root.is_dir():
        fail('Invalid prepared rootfs')
    config_digest = state['config_digest']
    if not re.fullmatch(r'sha256:[0-9a-f]{64}', config_digest):
        fail('Invalid prepared config digest')
    config_blob = owned(WORK / 'layout/blobs/sha256' / config_digest.split(':')[1], True)
    if digest(config_blob) != config_digest.split(':')[1]:
        fail('Image config integrity check failed')
    config = json.loads(config_blob.read_text())['config']
    model = owned(args.model, True)
    if not model.is_dir():
        fail('Model must be a directory on the data volume')
    scratch = owned(args.scratch)
    forbidden = (WORK, model, BASE / 'tools')
    if any(scratch == p or scratch.is_relative_to(p) or p.is_relative_to(scratch) for p in forbidden):
        fail('Scratch must be disjoint from runtime, tools and model')
    if shutil.disk_usage(BASE).free < 40 * GIB:
        fail('Less than 40 GiB data-volume reserve remains')
    scratch.mkdir(parents=True, mode=0o700, exist_ok=True)
    if scratch.stat().st_mode & 0o077:
        fail('Scratch directory must be mode 0700')
    for name in ('home', 'tmp', 'cache', 'artifacts', 'run', 'shm'):
        owned(scratch / name).mkdir(mode=0o700, exist_ok=True)
    executable = container_path(root, command[0])
    if not executable.is_file() or not os.access(executable, os.X_OK):
        fail(f'Image executable not present/executable: {command[0]}')
    env = {}
    for item in config.get('Env', []):
        key, separator, value = item.partition('=')
        if not separator or not ENV_NAME.fullmatch(key):
            fail('Malformed image environment')
        env[key] = value
    extra_keys = []
    if args.env_file:
        source = owned(args.env_file, True)
        if not source.is_file() or source.stat().st_mode & 0o077:
            fail('Environment file must be owner-only regular file on the data volume')
        extra = json.loads(source.read_text())
        if not isinstance(extra, dict):
            fail('Environment file must be a JSON string map')
        for key, value in extra.items():
            if (not ENV_NAME.fullmatch(key) or not isinstance(value, str) or '\x00' in value
                    or key.startswith(('LD_', 'DYLD_', 'PYTHON'))
                    or key in ('PATH', 'HOME', 'TMPDIR', 'XDG_CACHE_HOME', 'XDG_RUNTIME_DIR')):
                fail(f'Unsafe explicit environment override: {key}')
            env[key] = value
        extra_keys = sorted(extra)
    # Preserve image Python/CUDA/venv paths, while removing host/temp leakage.
    env.setdefault('PATH', '/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin')
    if any(not entry.startswith('/') for entry in env['PATH'].split(':')):
        fail('Image PATH contains relative entries; review image before launch')
    env.update(HOME='/trial/home', TMPDIR='/trial/tmp', TMP='/trial/tmp', TEMP='/trial/tmp',
               XDG_CACHE_HOME='/trial/cache', XDG_CONFIG_HOME='/trial/home/.config',
               XDG_DATA_HOME='/trial/home/.local/share', XDG_RUNTIME_DIR='/trial/run',
               HF_HOME='/trial/cache/huggingface', HF_HUB_CACHE='/trial/cache/huggingface/hub',
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               TORCH_HOME='/trial/cache/torch', TORCH_EXTENSIONS_DIR='/trial/cache/torch-extensions',
               TRITON_CACHE_DIR='/trial/cache/triton', CUDA_CACHE_PATH='/trial/cache/cuda',
               UV_CACHE_DIR='/trial/cache/uv', PIP_CACHE_DIR='/trial/cache/pip',
               PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1', NCCL_DEBUG='WARN')
    # Do not select the CUDA forward-compat driver supplied by the image over
    # the actually installed host driver. Other image runtime library paths stay.
    library_path = [p for p in env.get('LD_LIBRARY_PATH', '').split(':') if p and '/compat' not in p and '/stubs' not in p]
    if any(not p.startswith('/') for p in library_path):
        fail('Relative image LD_LIBRARY_PATH')
    libraries, dependencies = driver_bindings(root) if args.gpu else ({}, [])
    if args.gpu:
        library_path.insert(0, '/host-driver/lib')
        for required in ('/dev/nvidiactl', '/dev/nvidia-uvm'):
            if required not in args.device:
                fail(f'GPU serving requires explicitly selected {required}')
        if not any(re.fullmatch(r'/dev/nvidia[0-9]+', node) for node in args.device):
            fail('Select at least one NVIDIA GPU device')
    env['LD_LIBRARY_PATH'] = ':'.join(library_path)
    argv = [bwrap, '--die-with-parent', '--new-session', '--unshare-user', '--unshare-pid',
            '--unshare-ipc', '--unshare-uts', '--unshare-cgroup', '--cap-drop', 'ALL',
            '--clearenv', '--tmpfs', '/']
    # Assemble immutable image entries on an ephemeral root so new mount points
    # do not require modifying the extracted image or writing through an RO bind.
    masked = {'proc', 'dev', 'sys', 'tmp', 'run', 'trial', 'model', 'host-driver'}
    for entry in sorted(root.iterdir()):
        if entry.name in masked:
            continue
        destination = '/' + entry.name
        if entry.is_symlink():
            argv += ['--symlink', os.readlink(entry), destination]
        elif entry.is_dir() or entry.is_file():
            argv += ['--ro-bind', str(entry), destination]
        else:
            fail(f'Unsupported image root entry: {entry.name}')
    auth_path = '/sgl-workspace/sglang/python/sglang/srt/utils/auth.py'
    strict_auth_value = os.environ.get('INFER_STRICT_AUTH')
    if not strict_auth_value or not Path(strict_auth_value).is_absolute():
        fail('INFER_STRICT_AUTH must name an absolute authentication middleware path')
    strict_auth = owned(Path(strict_auth_value), True)
    if (digest(container_path(root, auth_path)) != '1ecd821d5fefbb196c05f33e6ee1e0cf5731cca03b27e4cce5f563ba20e6b971'
            or digest(strict_auth) != '6c8b9b321e0aac4ac35f5946e116c10acc6ca2ddf521efc0d67c881136d6e472'):
        fail('Unexpected authentication middleware generation')
    argv += ['--ro-bind', str(strict_auth), auth_path]
    argv += ['--proc', '/proc', '--dev', '/dev',
             '--bind', str(scratch), '/trial', '--ro-bind', str(model), '/model',
             '--bind', str(scratch / 'tmp'), '/tmp', '--bind', str(scratch / 'tmp'), '/var/tmp',
             '--bind', str(scratch / 'run'), '/run', '--bind', str(scratch / 'shm'), '/dev/shm']
    if not args.host_network:
        argv.append('--unshare-net')
    # Mask any image /sys tree; no host sysfs, home, /usr or whole /dev bind.
    argv += ['--tmpfs', '/sys']
    if libraries:
        argv += ['--dir', '/host-driver', '--dir', '/host-driver/lib']
    for name, path in sorted(libraries.items()):
        argv += ['--ro-bind', str(path), '/host-driver/lib/' + name]
    for node in args.device:
        if not DEVICE.fullmatch(node):
            fail(f'Device not in the NVIDIA allowlist: {node}')
        path = Path(node)
        if path.is_symlink() or not stat.S_ISCHR(path.stat().st_mode) or not os.access(path, os.R_OK | os.W_OK):
            fail(f'Selected device is not an accessible character device: {node}')
        argv += ['--dev-bind', node, node]
    cwd = config.get('WorkingDir') or '/'
    if not cwd.startswith('/') or not container_path(root, cwd).is_dir():
        fail(f'Invalid image WorkingDir: {cwd}')
    for key, value in sorted(env.items()):
        argv += ['--setenv', key, value]
    argv += ['--remount-ro', '/', '--chdir', cwd, '--', *command]
    report = {'image': IMAGE, 'index_digest': INDEX, 'amd64_digest': CHILD,
              'rootfs': str(root), 'model': str(model), 'scratch': str(scratch),
              'command': [
                  '[REDACTED]' if i and command[i - 1] == '--api-key'
                  else '--api-key=[REDACTED]' if item.startswith('--api-key=') else item
                  for i, item in enumerate(command)],
              'port': args.port, 'gpu': args.gpu, 'devices': args.device,
              'network': 'HOST NETWORK: public authenticated 8080, NO EGRESS ISOLATION' if args.host_network else 'private network namespace',
              'driver_libraries': dependencies, 'environment_keys': sorted(env),
              'private_environment_keys': extra_keys,
              'image_entrypoint_not_executed': config.get('Entrypoint'),
              'image_cmd_not_executed': config.get('Cmd'),
              'resource_limits': 'parent cgroup/deadline/resource monitor REQUIRED; launcher sets none',
              'abi_status': 'unverified until parent CPU/GPU smoke',
              'read_only_rootfs': True, 'read_only_model': True}
    atomic(scratch / 'artifacts/launch-plan.json', report)
    print(json.dumps(report, indent=2), flush=True)
    if args.print_plan:
        return
    # env has been cleared for the payload by bwrap; the helper itself also gets
    # no inherited credentials, display sockets, proxy variables or loader hooks.
    os.execve(bwrap, argv, {'PATH': '/usr/bin:/bin', 'HOME': str(scratch / 'home'),
                          'TMPDIR': str(scratch / 'tmp')})


def main():
    from quality_sglang_evidence import production_config
    parser = argparse.ArgumentParser(description='Pinned SGLang production launcher v1; no downloads')
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--public-8080', action='store_true', required=True)
    options = parser.parse_args()
    config = production_config(options.config)
    scratch = owned(Path(config['scratch']))
    scratch.mkdir(parents=True, mode=0o700, exist_ok=True)
    environment = scratch / 'production-environment.json'
    atomic(environment, config['environment'])
    os.chmod(environment, 0o600)
    args = argparse.Namespace(model=Path(config['model_path']), scratch=scratch, port=8080,
        gpu=True, device=['/dev/nvidia0', '/dev/nvidiactl', '/dev/nvidia-uvm'],
        host_network=True, env_file=environment, print_plan=False, command=config['argv'])
    launch(args)


if __name__ == '__main__':
    main()
