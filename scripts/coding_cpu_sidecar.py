"""Run-owned, loopback-only CPU adviser for bench-coding-cpu (never a picker backend)."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import lru_cache
import hashlib
import http.client
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import stat
import subprocess
import tempfile
import threading
import time

from coding_cpu_episode import Failure, ev


BIN = Path.home() / 'app/llama.cpp/build/bin'
CUDA = Path.home() / 'app/deps/usr/local/cuda-12.8/lib64'
SERVER = BIN / 'llama-server'
MODEL = Path.home() / 'local/infer/models/bartowski__Qwen2.5-Coder-7B-Instruct-GGUF/Qwen2.5-Coder-7B-Instruct-Q5_K_M.gguf'
MODEL_IN = '/model/' + MODEL.name
KEY_IN = '/auth/helper-key'
ALIAS = 'qwen25-coder-7b-q5-cpu'
CPUS = frozenset(range(16, 20))
CTX, CAP, MARGIN = 8192, 192, 32
HOST, PORT = '127.0.0.1', 18087
GIB = 1 << 30
_FROZEN_INPUTS = None
CG = Path('/sys/fs/cgroup')
PROC = Path('/proc')
ENV = {'HOME': str(Path.home()), 'PATH': '/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES': '',
       'OMP_WAIT_POLICY': 'PASSIVE', 'LD_LIBRARY_PATH': f'{BIN}:{CUDA}'}
PROPERTIES = ('LoadState,ActiveState,Result,Transient,Description,InvocationID,MainPID,'
              'ControlGroup,Restart,KillMode,UMask,TimeoutStopUSec,RuntimeMaxUSec')


class HelperUnavailable(RuntimeError):
    """F is ineligible. Never used for a live batch or ambiguous teardown."""


class HelperSafetyError(RuntimeError):
    """Resource violation or unsafe ownership/cleanup; end the campaign."""


def _require(ok, message):
    if not ok:
        raise RuntimeError(message)


def _exe(name):
    path = shutil.which(name, path='/usr/bin:/bin')
    _require(path is not None, f'missing executable: {name}')
    return Path(path).resolve(strict=True)


def _cmd(name, *args, timeout=4, checked=True):
    env = {k: os.environ[k] for k in ('HOME', 'XDG_RUNTIME_DIR', 'DBUS_SESSION_BUS_ADDRESS') if k in os.environ}
    result = subprocess.run([_exe(name), *args], env=dict(env, PATH='/usr/bin:/bin', LC_ALL='C'),
                            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)
    if checked and result.returncode:
        # Do not serialize command lines, server responses or child logs into receipts.
        raise RuntimeError(f'{name} failed (exit {result.returncode})')
    return result


def _cpu_list(text):
    cpus = set()
    for entry in text.strip().split(','):
        bounds = entry.strip().split('-')
        _require(len(bounds) in (1, 2) and all(n.isdecimal() for n in bounds), 'invalid CPU list')
        lo, hi = int(bounds[0]), int(bounds[-1])
        _require(0 <= lo <= hi < 65536, 'invalid CPU range')
        cpus.update(range(lo, hi + 1))
    return cpus


def _topology():
    sys_cpu = Path('/sys/devices/system/cpu')
    models = {line.split(':', 1)[1].strip() for line in (PROC / 'cpuinfo').read_text().splitlines()
              if line.split(':', 1)[0].strip() == 'model name'}
    _require(len(models) == 1 and re.search(r'\bi7-14700\b', next(iter(models))), 'expected Intel i7-14700')
    atom = _cpu_list(Path('/sys/bus/event_source/devices/cpu_atom/cpus').read_text())
    _require(CPUS <= atom and CPUS <= _cpu_list((sys_cpu / 'online').read_text())
             and CPUS <= os.sched_getaffinity(0), 'CPUs 16–19 are not four available Intel Atom/E CPUs')
    cores = {}
    for n in sorted(CPUS):
        topo = sys_cpu / f'cpu{n}/topology'
        _require(_cpu_list((topo / 'thread_siblings_list').read_text()) == {n}, 'helper CPU has an SMT sibling')
        cores[n] = tuple(int((topo / k).read_text()) for k in ('physical_package_id', 'core_id'))
    _require(len(set(cores.values())) == len(CPUS), 'helper CPUs share physical cores')
    return {'model': models.pop(), 'atom_cpus': sorted(atom), 'package_and_core': cores}


def _file_id(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


@lru_cache(maxsize=128)
def _digest(path, identity):
    with path.open('rb') as f:
        _require(stat.S_ISREG(os.fstat(f.fileno()).st_mode) and identity[2] > 0, f'not a regular input: {path}')
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    _require(_file_id(path) == identity, f'helper input changed during hashing: {path}')
    return digest


def freeze_inputs():
    """Admission inventory, reusable across fresh helper generations in one coordinator."""
    paths = {MODEL, SERVER, *(BIN.glob('*.so*')), *(CUDA / name for name in
              ('libcudart.so.12', 'libcublas.so.12', 'libcublasLt.so.12')),
             *(_exe(name) for name in ('systemd-run', 'bwrap', 'taskset', 'env'))}
    for name in ('libllama.so.0', 'libllama-server-impl.so', 'libggml-cpu.so.0', 'libggml-cuda.so.0'):
        _require((BIN / name).is_file(), f'missing helper dependency: {name}')
    _require(os.access(SERVER, os.X_OK), 'helper server is not executable')
    global _FROZEN_INPUTS
    inventory = {str(p): _digest(p.resolve(strict=True), _file_id(p)) for p in sorted(paths)}
    if _FROZEN_INPUTS is None:
        _FROZEN_INPUTS = inventory.copy()
    _require(_FROZEN_INPUTS == inventory, 'helper input digests changed since admission')
    return inventory


def _mem_available():
    match = re.search(r'^MemAvailable:\s+(\d+) kB$', (PROC / 'meminfo').read_text(), re.M)
    _require(match is not None, 'MemAvailable not reported')
    return int(match[1]) * 1024


def _private_dir(path):
    s = path.lstat()
    _require(path.resolve(strict=True) == path and stat.S_ISDIR(s.st_mode) and s.st_uid == os.getuid()
             and not s.st_mode & 0o077, 'expected a real, owner-only directory')


def _binds(key_file):
    paths = [Path(p) for p in ('/usr/lib', '/usr/lib64', '/lib', '/lib64', '/etc/ld.so.cache') if Path(p).exists()]
    return {**{str(p): p.resolve(strict=True) for p in [*paths, BIN, CUDA]},
            MODEL_IN: MODEL.resolve(strict=True), KEY_IN: key_file}


def _server_args():
    return [str(SERVER), '--device', 'none', '-ngl', '0', '--fit', 'off', '--no-kv-offload', '--no-op-offload',
            '-a', ALIAS, '-m', MODEL_IN, '-c', '8192', '-np', '1', '-ctk', 'f16', '-ctv', 'f16',
            '-fa', 'off', '-b', '256', '-ub', '128', '--jinja', '--no-context-shift', '--no-cache-prompt',
            '--cache-ram', '0', '-t', '4', '-tb', '4', '--cpu-range', '16-19', '--cpu-range-batch', '16-19',
            '--cpu-strict', '1', '--cpu-strict-batch', '1', '--poll', '0', '--poll-batch', '0',
            '--threads-http', '2', '--offline', '--no-webui', '--host', HOST, '--port', str(PORT),
            '--api-key-file', KEY_IN, '--metrics', '--slots']


def _sandbox(binds):
    cmd = [str(_exe('env')), '-i', str(_exe('taskset')), '-c', '16-19', str(_exe('bwrap')),
           '--unshare-all', '--share-net', '--die-with-parent', '--new-session', '--cap-drop', 'ALL', '--clearenv',
           '--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp', '--tmpfs', ENV['HOME']]
    for dest, src in binds.items():
        cmd += ['--ro-bind', str(src), dest]
    for key, value in ENV.items():
        cmd += ['--setenv', key, value]
    return cmd + ['--chdir', ENV['HOME'], '--remount-ro', '/', '--', *_server_args()]


def _numbers(path):
    return {k: int(v) for k, v in (line.split() for line in path.read_text().splitlines())}


def _proc_group(pid):
    rows = (PROC / str(pid) / 'cgroup').read_text().splitlines()
    return next((row[3:] for row in rows if row.startswith('0::/')), None)


def _start_ticks(pid):
    return int((PROC / str(pid) / 'stat').read_text().rsplit(')', 1)[1].split()[19])


def _sockets():
    # All listeners on this port, v4 and v6, including ones whose owner we cannot inspect.
    rows = []
    for family in ('tcp', 'tcp6'):
        for line in (PROC / 'net' / family).read_text().splitlines()[1:]:
            fields = line.split()
            addr, port = fields[1].split(':')
            if int(port, 16) == PORT:
                rows.append((family, addr, fields[2], fields[3], int(fields[7]), int(fields[9])))
    return rows


def _listeners():
    return [s for s in _sockets() if s[3] == '0A']


def _loopback_inode(rows):
    _require(len(rows) == 1, 'helper port has no unique listener')
    family, addr, _, _, uid, inode = rows[0]
    _require((family, addr, uid) == ('tcp', '0100007F', os.getuid()) and inode > 0,
             'helper listener is not owned IPv4 loopback')
    return inode


def _socket_fds(pid):
    links = set()
    for fd in (PROC / str(pid) / 'fd').iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:  # another HTTP connection closed
            continue
        if target.startswith('socket:['):
            links.add(int(target[8:-1]))
    return links


def _gpu_pids():
    r = _cmd('nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits')
    rows = [line.strip() for line in r.stdout.splitlines()]
    _require(not r.stderr.strip() and all(s.isdecimal() and int(s) > 0 for s in rows), 'incomplete NVML inventory')
    return {int(v) for v in rows}


def _namespace(pid, binds, root):
    p = PROC / str(pid)
    namespaces = {}
    for ns in ('mnt', 'pid', 'ipc', 'uts', 'user', 'net'):
        namespaces[ns] = (p / 'ns' / ns).stat().st_ino
        shared = namespaces[ns] == (PROC / 'self/ns' / ns).stat().st_ino
        _require(shared == (ns == 'net'), f'wrong helper {ns} namespace')
    _require((p / 'exe').samefile(SERVER), 'wrong helper executable')
    args = (p / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    _require(args == _server_args(), 'helper argv mismatch')
    env = dict(entry.split('=', 1) for entry in (p / 'environ').read_bytes().decode().split('\0') if entry)
    _require(all(env.get(k) == v for k, v in ENV.items()) and not (set(env) - ENV.keys() - {'PWD'}),
             'unexpected helper environment')
    box = p / 'root'
    mounts = {}
    for line in (p / 'mountinfo').read_text().splitlines():
        left, right = line.split(' - ', 1)
        fields = left.split()
        mounts[fields[4]] = (fields[5].split(','), right.split()[0])
    _require('ro' in mounts['/'][0] and mounts['/proc'][1] == 'proc' and mounts['/dev'][1] == 'tmpfs',
             'missing private, restricted root/proc/dev')
    for dest, src in binds.items():
        _require('ro' in mounts[dest][0] and src.samefile(box / dest.lstrip('/')), f'wrong read-only mount: {dest}')
    for dest in ('/tmp', ENV['HOME']):
        _require(mounts[dest][1] == 'tmpfs' and 'rw' in mounts[dest][0], 'missing private scratch mount')
    _require(all(dest in binds or dest in ('/', '/tmp', ENV['HOME'], '/proc', '/dev')
                 or dest.startswith(('/dev/', '/proc/')) for dest in mounts), 'unexpected helper mount')
    _require(not any(f.name.startswith(('nvidia', 'dri', 'kfd', 'renderD')) for f in (box / 'dev').iterdir()),
             'GPU device visible inside helper')
    for hidden in (root, Path.home() / '.config/strata', Path(__file__).resolve().parent, MODEL.parent):
        _require(not (box / hidden.relative_to('/')).exists(), 'host workspace, credentials or model store visible')
    caps = re.search(r'^CapEff:\s*(\w+)$', (p / 'status').read_text(), re.M)
    _require(caps and int(caps[1], 16) == 0, 'helper retains effective capabilities')
    return {'namespace_inodes': namespaces, 'mounts': mounts, 'argv': args, 'env': env,
            'effective_caps': 0, 'executable_sha256': _digest(SERVER.resolve(strict=True), _file_id(SERVER))}


@dataclass(frozen=True)
class HelperClient:
    """Worker capability: only a credential for this private port and its pinned peer."""
    _key: str = field(repr=False)
    pid: int
    ticks: int
    group: str
    inode: int

    def _peer(self):
        _require(_start_ticks(self.pid) == self.ticks and _proc_group(self.pid) == self.group,
                 'helper server generation changed')
        _require(_loopback_inode(_listeners()) == self.inode and self.inode in _socket_fds(self.pid),
                 'helper listener generation changed')

    @contextmanager
    def _open(self, route, payload, timeout, *, auth=True, stream=False, window=None):
        # No proxy lookup, DNS, redirect following or implicit HTTP retry. Establish and
        # attribute the accepted peer FD *before* sending either a secret or a prompt.
        self._peer()
        connection = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
        try:
            connection.connect()
            remote = '0100007F:%04X' % connection.sock.getsockname()[1]
            until = time.monotonic() + min(timeout, 2)
            while True:
                matches = [s[5] for s in _sockets() if s[:4] == ('tcp', '0100007F', remote, '01')]
                if len(matches) == 1 and matches[0] in _socket_fds(self.pid):
                    break
                _require(time.monotonic() < until, 'cannot attribute accepted helper connection')
                time.sleep(.01)
            self._peer()
            headers = {'Accept': 'text/event-stream' if stream else 'application/json', 'Connection': 'close'}
            data = None
            if auth:
                headers['Authorization'] = 'Bearer ' + self._key
            if payload is not None:
                headers['Content-Type'] = 'application/json'
                data = ev.encode(payload)
            if window is not None:
                window['chat_start'] = time.monotonic()
            connection.request('POST' if data is not None else 'GET', route, data, headers)
            with connection.getresponse() as response:
                yield response
        finally:
            connection.close()

    def _json(self, route, payload=None, *, timeout=5, auth=True, status=200):
        with self._open(route, payload, timeout, auth=auth) as res:
            _require(res.status == status, f'helper {route}: HTTP {res.status}, expected {status}')
            if status != 200:
                return None
            _require(res.headers.get_content_type() == 'application/json', 'helper metadata is not JSON')
            raw = res.read(2**20 + 1)
            _require(len(raw) <= 2**20, 'helper metadata exceeded size cap')
            return ev.strict_json(raw)

    def _idle(self):
        slots = self._json('/slots')
        _require(isinstance(slots, list) and len(slots) == 1 and type(slots[0].get('id')) is int
                 and slots[0].get('n_ctx') == CTX and slots[0].get('is_processing') is False,
                 'helper must have one idle 8192 slot')
        return {'slot': slots[0]['id'], 'n_ctx': CTX, 'is_processing': False}

    def advise(self, messages, seed, max_tokens, timeout):
        _require(isinstance(messages, list) and messages and all(isinstance(m, dict) and set(m) == {'role', 'content'}
                 and m['role'] in ('system', 'user') and type(m['content']) is str for m in messages),
                 'expected text-only public adviser messages')
        _require(type(seed) is int and type(max_tokens) is int and 0 < max_tokens <= CAP, 'invalid adviser budget')
        _require(math.isfinite(timeout) and timeout > 0, 'expired adviser deadline')
        timeout = min(timeout, 120)
        payload = {'messages': messages, 'model': ALIAS, 'temperature': 0, 'seed': seed, 'max_tokens': max_tokens,
                   'chat_template_kwargs': {'enable_thinking': False}, 'cache_prompt': False,
                   'stream': True, 'stream_options': {'include_usage': True}}
        def deny_tool(_):
            raise Failure('adviser_tool_attempt', safety=True)
        # A single absolute budget covers the template, tokenization, connect and full SSE.
        with ev.deadline(timeout):
            prompt = self._json('/apply-template', payload, timeout=timeout)['prompt']
            _require(isinstance(prompt, str) and prompt, 'missing rendered helper template')
            tokens = self._json('/tokenize', {'content': prompt, 'add_special': True, 'parse_special': True},
                                timeout=timeout)['tokens']
            _require(isinstance(tokens, list) and tokens and all(type(t) is int and t >= 0 for t in tokens),
                     'invalid helper tokenization')
            count = len(tokens)
            _require(count + CAP + MARGIN <= CTX, 'helper prompt exceeds safe 8K budget')
            evidence, window = {}, {}
            with self._open('/v1/chat/completions', payload, timeout, stream=True, window=window) as res:
                _require(res.status == 200 and res.headers.get_content_type() == 'text/event-stream',
                         f'helper returned non-SSE or HTTP {res.status}')
                result = ev.parse_sse(res, window['chat_start'], evidence, on_tool_attempt=deny_tool, expected_model=ALIAS)
                window['chat_end'] = time.monotonic()
            for event in evidence['events']:
                if event['data'] == '[DONE]':
                    continue
                frame = ev.strict_json(event['data'])
                _require(frame.get('model') == ALIAS, 'missing or wrong helper SSE identity')
                _require(not frame.get('truncated'), 'helper truncated its context')
                if any(c.get('delta', {}).get('function_call') is not None for c in frame.get('choices', [])):
                    deny_tool(None)
            u = result['usage']
            _require(type(u.get('prompt_tokens')) is int and u['prompt_tokens'] == count,
                     'helper prompt usage differs from template count')
            generated = u.get('completion_tokens')
            # A valid length stop/empty answer is a model failure, not a broken cell:
            # the episode records the wire use and adjudicates it with the same rule as E.
            _require(type(generated) is int and 0 <= generated <= max_tokens, 'invalid helper completion usage')
            _require('total_tokens' not in u or u['total_tokens'] == count + generated, 'inconsistent helper usage')
            self._peer()
            return dict(result, **window, served_model=ALIAS, template_tokens=count,
                        reserved_output=CAP, context_margin=MARGIN)


class Helper:
    """Single-use generation. Caller verifies SC4 warm and drains workers before stop."""
    def __init__(self, root: Path):
        self.root = Path(root).absolute()
        nonce = secrets.token_hex(16)
        self.unit = f'coding-cpu-{nonce}.service'
        self.description = 'Private coding CPU adviser ' + secrets.token_hex(16)
        self.invocation = self.group = self.client = None
        self._tmp = None
        self._submitted = False
        self._closed = False
        self._ready = False
        self._inode = None
        self._log_cursor = None
        self._observer_lock = threading.Lock()
        self.peak = 0
        self.details = {'unit': self.unit}

    def _info(self):
        r = _cmd('systemctl', '--user', 'show', '--property=' + PROPERTIES, '--', self.unit, checked=False)
        fields = dict(s.split('=', 1) for s in r.stdout.splitlines() if '=' in s)
        if fields.get('LoadState') == 'not-found':
            return None
        _require(r.returncode == 0 and fields.get('LoadState') == 'loaded', 'cannot establish helper unit state')
        if fields.get('Description') != self.description or fields.get('Transient') != 'yes':
            raise HelperSafetyError('helper unit ownership is ambiguous')
        inv, group = fields.get('InvocationID', ''), fields.get('ControlGroup', '')
        if not re.fullmatch('[0-9a-f]{32}', inv) or (self.invocation and self.invocation != inv):
            raise HelperSafetyError('helper invocation absent or replaced')
        if group and (not group.startswith('/') or Path(group).name != self.unit or '..' in Path(group).parts
                      or self.group and self.group != group):
            raise HelperSafetyError('helper cgroup path changed')
        self.invocation = inv
        if group:
            self.group = group
        return fields

    def _group_evidence(self, info):
        _require(self.group is not None, 'missing helper cgroup')
        path = CG / self.group[1:]
        inode = path.stat().st_ino
        _require(self._inode in (None, inode), 'helper cgroup inode changed')
        self._inode = inode
        _require((path / 'memory.max').read_text().strip() == str(10 * GIB)
                 and (path / 'memory.swap.max').read_text().strip() == '0'
                 and (path / 'pids.max').read_text().strip() == '64', 'wrong helper resource limits')
        resources = _numbers(path / 'memory.events')
        swap = int((path / 'memory.swap.current').read_text())
        if swap or resources['oom'] or resources['oom_kill'] or info['Result'] == 'oom-kill':
            raise HelperSafetyError('helper cgroup incurred swap or OOM')
        self.peak = max(self.peak, int((path / 'memory.peak').read_text()))
        _require(not any(x.is_dir() for x in path.iterdir()), 'unexpected nested helper cgroup')
        pids = {int(n) for n in (path / 'cgroup.procs').read_text().split()}
        _require(pids and int(info['MainPID']) in pids, 'missing helper MainPID in cgroup')
        gpu = _gpu_pids()
        _require(not pids & gpu, 'helper cgroup appeared in NVML compute inventory')
        affinities = {}
        for pid in sorted(pids):
            _require(_proc_group(pid) == self.group, 'helper process moved cgroup')
            seen = {}
            for task in (PROC / str(pid) / 'task').iterdir():
                try:
                    mask = os.sched_getaffinity(int(task.name))
                except ProcessLookupError:
                    continue
                _require(mask and mask <= CPUS, 'helper thread escaped CPU affinity 16–19')
                seen[int(task.name)] = sorted(mask)
            _require(seen, 'missing helper effective affinity')
            affinities[pid] = seen
        return {'sampled_ns': time.monotonic_ns(), 'unit': self.unit, 'invocation': self.invocation,
                'group': self.group, 'cgroup_inode': inode, 'pids': sorted(pids), 'affinity': affinities,
                'cpu_stat': _numbers(path / 'cpu.stat'), 'memory_current': int((path / 'memory.current').read_text()),
                'memory_peak': self.peak, 'memory_events': resources, 'swap_current': swap,
                'gpu_compute_pids': sorted(gpu)}

    def _active(self):
        info = self._info()
        if info and info.get('Result') == 'oom-kill':
            raise HelperSafetyError('helper unit failed with OOM')
        _require(info and info['ActiveState'] == 'active', 'helper not active: ' + (info['Result'] if info else 'gone'))
        _require(info['KillMode'] == 'control-group' and info['Restart'] == 'no' and info['UMask'] == '0077'
                 and info['TimeoutStopUSec'] == '15s' and info['RuntimeMaxUSec'] == '45min',
                 'wrong helper lifecycle policy')
        return info

    def audit(self):
        """Read-only, safe in the observer thread: no signal deadlines or chat requests."""
        with self._observer_lock:
            _require(self._ready and not self._closed and self.client is not None, 'helper is not ready for audit')
            row = self._group_evidence(self._active())
            self.client._peer()
            masks = row['affinity'].get(self.client.pid, {}).values()
            _require(set().union(*masks) == CPUS, 'server threads do not cover the four designated E-cores')
            return dict(row, listener_pid=self.client.pid, listener_inode=self.client.inode,
                        log_window=self._log_window())

    def _log_window(self):
        dev, ino, offset = self._log_cursor
        with (self._tmp / 'engine.log').open('rb') as f:
            info = os.fstat(f.fileno())
            _require((info.st_dev, info.st_ino) == (dev, ino) and offset <= info.st_size <= offset + 2**20,
                     'missing, rotated or oversized helper log window')
            # Overlap the regex scan across samplings if a write was split at the boundary.
            f.seek(max(0, offset - 256))
            data = f.read(info.st_size - f.tell())
        text = data.decode('utf-8', 'replace')
        _require(not ev.RECOVERY.search(text)
                 and not re.search(r'retrying with smaller batch size|failed to allocate', text, re.I),
                 'allocation, nonfinite or recovery event in CPU helper log')
        self._log_cursor = dev, ino, info.st_size
        return {'start': offset, 'end': info.st_size,
                'sha256': hashlib.sha256(data[min(256, offset):]).hexdigest()}

    def _placement(self):
        log = self._tmp / 'engine.log'
        with log.open('rb') as f:
            text = f.read(2**20 + 1)
            ident = os.fstat(f.fileno())
            offset = f.tell()
        _require(len(text) <= 2**20, 'helper startup log exceeds cap')
        text = text.decode('utf-8', 'replace')
        rows = re.findall(r'\b([\w.-]+)\s+(model|KV|compute) buffer size\s*=\s*([\d.]+) MiB', text)
        _require(all(re.fullmatch(r'CPU(?:_\w+)?', device) for device, _, _ in rows)
                 and {'model', 'KV'} <= {kind for _, kind, size in rows if float(size) > 0}
                 and not re.search(r'offload(?:ed|ing) [1-9][0-9]*(?:/\d+)? (?:repeating )?layers? to GPU', text),
                 'positive CPU-only model and KV startup placement not proven')
        self._log_cursor = ident.st_dev, ident.st_ino, offset
        return [{'device': device, 'kind': kind, 'MiB': float(size)} for device, kind, size in rows]

    def _startup_diagnostic(self):
        # Do not copy arbitrary daemon output (including echoed credentials or prompts) into receipts.
        if self._tmp is None:
            return ''
        try:
            with (self._tmp / 'engine.log').open('rb') as f:
                raw = f.read(65536)
        except OSError:
            return ''
        bad = re.search(rb'error: invalid argument: (--?[A-Za-z0-9_-]+)\b', raw)
        if bad and bad[1].decode() in _server_args():
            return '; installed llama-server rejected ' + bad[1].decode()
        missing = re.search(rb'error while loading shared libraries: ([A-Za-z0-9_.+-]+):', raw)
        if missing:
            return '; missing sandbox runtime library ' + missing[1].decode()
        if b'bwrap:' in raw:
            return '; bubblewrap failed to initialize private namespace'
        return ''

    def start(self):
        _require(not self._submitted and not self._closed, 'helper is single-use')
        try:
            return self._start()
        except BaseException as cause:
            diagnostic = self._startup_diagnostic()
            try:
                self.stop()
            except Exception as failure:
                raise HelperSafetyError(f'helper startup failed ({cause}); cleanup unverified: {failure}') from failure
            if isinstance(cause, Exception) and not isinstance(cause, HelperSafetyError):
                raise HelperUnavailable(str(cause) + diagnostic) from cause
            raise

    def _start(self):
        _private_dir(self.root)
        _require(os.geteuid() != 0, 'never start CPU adviser as root')
        self.details['topology'] = _topology()
        _require(not _listeners(), 'port 18087 already occupied; no helper started')
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.bind((HOST, PORT))
        _require(_mem_available() >= 20 * GIB, 'helper needs at least 20 GiB MemAvailable')
        self.details['sha256'] = freeze_inputs()
        runtime = Path('/run/user') / str(os.getuid())
        _private_dir(runtime)
        self._tmp = Path(tempfile.mkdtemp(prefix='coding-cpu-', dir=runtime))
        key = secrets.token_urlsafe(48)
        key_file = self._tmp / 'key'
        with os.fdopen(os.open(key_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o400), 'w') as f:
            f.write(key + '\n')
        binds = _binds(key_file)
        log = self._tmp / 'engine.log'
        log.touch(mode=0o600, exist_ok=False)
        sandbox = _sandbox(binds)
        props = ['MemoryMax=10G', 'MemorySwapMax=0', 'TasksMax=64', 'KillMode=control-group', 'TimeoutStopSec=15s',
                 'RuntimeMaxSec=45min', 'Restart=no', 'UMask=0077', 'CPUAccounting=yes', 'MemoryAccounting=yes',
                 'CPUAffinity=16-19', 'LimitCORE=0', 'StandardOutput=file:' + str(log), 'StandardError=inherit']
        _require(self._info() is None and not _listeners(), 'helper unit or port occupied before launch')
        self.details['mem_available_before_start'] = _mem_available()
        _require(self.details['mem_available_before_start'] >= 20 * GIB, 'insufficient memory before helper launch')
        self._submitted = True  # even interruption of systemd-run must reconcile actual manager state
        start = time.monotonic()
        _cmd('systemd-run', '--user', '--quiet', '--service-type=exec', '--unit=' + self.unit,
             '--description=' + self.description, *('--property=' + prop for prop in props), '--', *sandbox, timeout=15)
        startup = []
        until = start + 150
        checked_namespace = False
        while time.monotonic() < until:
            row = self._group_evidence(self._active())
            startup.append(row)
            listeners = _listeners()
            if listeners:
                inode = _loopback_inode(listeners)
                if not checked_namespace:
                    owners = [p for p in row['pids'] if inode in _socket_fds(p)]
                    _require(len(owners) == 1, 'helper listener PID not uniquely attributed to unit cgroup')
                    pid = owners[0]
                    self.client = HelperClient(key, pid, _start_ticks(pid), self.group, inode)
                    self.details['sandbox'] = _namespace(pid, binds, self.root)
                    checked_namespace = True
                with ev.deadline(5), self.client._open('/health', None, 5, auth=False) as res:
                    if res.status == 200:
                        break
                    _require(res.status == 503, f'unexpected helper health status {res.status}')
            time.sleep(.75)
        else:
            raise RuntimeError('helper load-to-ready deadline exceeded')
        self.details.update(startup_samples=startup, load_to_ready_s=time.monotonic() - start,
                            group=self.group, invocation=self.invocation, listener_pid=self.client.pid,
                            listener_inode=self.client.inode, placement=self._placement())
        _require(freeze_inputs() == self.details['sha256'], 'helper inputs changed during load')
        with ev.deadline(15):
            self.client._json('/slots', auth=False, status=401)
            models = self.client._json('/v1/models')['data']
            _require(len(models) == 1 and models[0]['id'] == ALIAS and models[0]['meta']['n_ctx'] == CTX,
                     'incorrect helper model metadata')
            props = self.client._json('/props')
            _require(props['model_alias'] == ALIAS and props['model_path'] == MODEL_IN and props['total_slots'] == 1
                     and props['default_generation_settings']['n_ctx'] == CTX, 'incorrect helper runtime metadata')
            self.details['metadata'] = {'anonymous_slots_status': 401, 'model_id': models[0]['id'],
                                        'model_path': props['model_path'], 'n_ctx': models[0]['meta']['n_ctx'],
                                        'configured_slots': props['total_slots']}
            self.details['idle_before_warm'] = self.client._idle()
        warm = self.advise([{'role': 'user', 'content': 'What is 3+4? Reply with the single digit only.'}], 17, 16, 30)
        _require(warm['content'].strip() == '7' and warm['finish_reason'] == 'stop' and not warm['tool_calls']
                 and 0 < warm['usage']['completion_tokens'] < 16, 'helper failed normal arithmetic warm answer')
        with ev.deadline(5):
            self.details['idle_after_warm'] = self.client._idle()
        self._ready = True
        self.details.update(ready_audit=self.audit(), warm=warm, start_to_verified_s=time.monotonic() - start)
        key_file.unlink()  # read-only namespace bind remains live; never enter the receipt tree
        return self.details

    def advise(self, messages, seed, max_tokens, timeout):
        _require(self.client is not None and not self._closed, 'helper client unavailable')
        return self.client.advise(messages, seed, max_tokens, timeout)

    def stop(self):
        """Idempotent, synchronous stop. Never operate on a name alone or touch a foreign listener."""
        with self._observer_lock:
            return self._stop()

    def _stop(self):
        if self._closed:
            return self.details['cleanup']
        had_ready, self._ready = self._ready, False
        evidence_problem = None
        if self._submitted:
            info = self._info()
            violation = info is not None and info.get('Result') == 'oom-kill'
            if had_ready:
                try:
                    _require(info and info['ActiveState'] == 'active', 'ready helper disappeared before teardown')
                    self.client._peer()
                    self.details['before_stop'] = self._group_evidence(info)
                except Exception as exc:
                    evidence_problem = str(exc)
            if self.group:
                path = CG / self.group[1:]
                if path.exists():
                    _require(self._inode in (None, path.stat().st_ino), 'cannot stop replaced helper cgroup')
                    try:
                        events = _numbers(path / 'memory.events')
                        violation |= bool(events['oom'] or events['oom_kill'] or int((path / 'memory.swap.current').read_text()))
                        self.peak = max(self.peak, int((path / 'memory.peak').read_text()))
                    except (OSError, ValueError, KeyError) as exc:
                        # A telemetry failure cannot leave an identified, run-owned service running.
                        evidence_problem = 'missing final cgroup evidence: ' + str(exc)
            if info is not None and self._info() is not None:
                _cmd('systemctl', '--user', 'stop', '--', self.unit, timeout=22)
                info = self._info()
                if info and info['ActiveState'] == 'failed':
                    _cmd('systemctl', '--user', 'reset-failed', '--', self.unit)
            until = time.monotonic() + 5
            while True:
                gone = self._info() is None
                empty = not self.group or not (CG / self.group[1:]).exists() or (
                    _numbers(CG / self.group[1:] / 'cgroup.events')['populated'] == 0)
                if gone and empty and not _listeners():
                    break
                if time.monotonic() >= until:
                    raise HelperSafetyError('helper unit, cgroup or listener removal unverified')
                time.sleep(.1)
        else:
            violation = False  # port may have been occupied at admission; it is not ours
        final_log = None
        if self._log_cursor:
            try:
                final_log = self._log_window()
            except Exception as exc:
                evidence_problem = str(exc)
        if self._tmp:
            for path in (self._tmp / 'key', self._tmp / 'engine.log'):
                path.unlink(missing_ok=True)
            self._tmp.rmdir()
        self.client = None
        self._closed = True
        self.details['cleanup'] = {'verified': True, 'submitted': self._submitted, 'unit': self.unit,
                                   'invocation': self.invocation, 'group': self.group, 'memory_peak': self.peak,
                                   'unit_removed': True if self._submitted else None,
                                   'listener_gone': True if self._submitted else None,
                                   'cgroup_empty_or_gone': True if self._submitted else None,
                                   'oom_or_swap': violation, 'evidence_problem': evidence_problem,
                                   'final_log_window': final_log, 'end_ns': time.monotonic_ns()}
        if had_ready and evidence_problem:
            raise HelperSafetyError('helper stopped with invalid final evidence: ' + evidence_problem)
        if violation:
            raise HelperSafetyError('helper incurred OOM or swap before cleanup')
        return self.details['cleanup']
