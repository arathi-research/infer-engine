"""Private CPU llama-server for the Glimmer panels (llama.cpp b13559)."""
from contextlib import closing, contextmanager
from dataclasses import dataclass
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import socket
import stat
import struct
import subprocess
import time


TARGET = 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf'
DRAFT = 'dflash-' + TARGET
QWEN = 'Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
SOCKET = 'server.sock'


def argv(exe: Path, weights: Path, work: Path, *, slots, window, mode, threads,
         batch_threads, draft_max, kv='q8_0', target='glimmer', loading='auto',
         cache_prompt=False, ubatch=512) -> list[str]:
    """Build the exact command without starting a process or requiring the weights."""
    return _argv(exe, weights, work, slots=slots, window=window, mode=mode, threads=threads,
                 batch_threads=batch_threads, draft_max=draft_max, kv=kv, target=target,
                 loading=loading, cache_prompt=cache_prompt, ubatch=ubatch, cuda=False)


def _argv(exe, weights, work, *, slots, window, mode, threads, batch_threads, draft_max,
          kv, target, loading, cache_prompt, ubatch, cuda):
    sock = work.absolute() / SOCKET
    # --host is a CSV list; a second field could inadvertently bind TCP.
    if any(c in str(sock) for c in ',"\r\n') or len(os.fsencode(sock)) >= 108:
        raise ValueError('expected one short Unix socket path')
    if any(type(n) is not int or n <= 0 for n in (slots, window, threads, batch_threads)):
        raise ValueError('slots, window and thread counts must be positive integers')
    if type(ubatch) is not int or ubatch not in (128, 512):
        raise ValueError('unsupported physical batch size')
    if mode not in ('plain', 'ngram', 'dflash'):
        raise ValueError('unknown speculation mode')
    if mode != 'plain' and (type(draft_max) is not int or not 1 <= draft_max <= 1024):
        raise ValueError('invalid speculative proposal length')
    if target not in ('glimmer', 'qwen4-iq4-xs'):
        raise ValueError('unknown target')
    if target != 'glimmer' and mode == 'dflash':
        raise ValueError('DFlash2 requires the Glimmer target')
    weights = weights.absolute()
    model = TARGET if target == 'glimmer' else QWEN
    device, layers = ('CUDA0', 'all') if cuda else ('none', '0')
    args = [
        str(exe.absolute()), '--model', str(weights / model), '--alias', target,
        '--offline', '--host', str(sock), '--no-webui', '--no-mmproj',
        '--device', device, '-ngl', layers, *(() if cuda else ('--no-kv-offload', '--no-op-offload')),
        '--fit', 'off',
        '-t', str(threads), '-tb', str(batch_threads), '--ubatch-size', str(ubatch), '--flash-attn', 'on',
        '--cache-type-k', kv, '--cache-type-v', kv,
        '--slots', '-np', str(slots), '-c', str(slots * window), '--no-kv-unified',
        '--kv-unified-per-slot', str(window), '--cont-batching', '--no-context-shift',
        '--cache-ram', '0', '--no-cache-idle-slots',
        '--cache-prompt' if cache_prompt else '--no-cache-prompt',
        '--log-timestamps', '--log-colors', 'off', '--verbosity', '4',
    ]
    if loading not in ('auto', 'mmap', 'dio'):
        raise ValueError('unknown loading profile')
    if loading == 'dio':
        # b13559 maps lazy tensors independently of how it reads the backbone.
        args += ['--load-mode', 'dio', '--lazy-mode', 'on' if target == 'qwen4-iq4-xs' else 'off']
    elif loading == 'mmap' or target == 'qwen4-iq4-xs':
        args += ['--load-mode', 'mmap']
        if target == 'qwen4-iq4-xs':
            args += ['--lazy-mode', 'on']
        if loading == 'mmap':
            args += ['--no-repack']
    if mode == 'ngram':
        # ngram-simple searches just this sequence's history. A match must yield
        # at least N following tokens, so N > M would silently disable drafting.
        args += ['--spec-type', 'ngram-simple', '--spec-ngram-simple-size-n', str(min(4, draft_max)),
                 '--spec-ngram-simple-size-m', str(draft_max)]
    elif mode == 'dflash':
        args += ['--spec-type', 'draft-dflash2', '--spec-draft-model', str(weights / DRAFT),
                 '--spec-draft-n-max', str(draft_max), '--spec-draft-device', device,
                 '--spec-draft-ngl', layers, '--spec-draft-n-ubatch', str(ubatch),
                 '--spec-draft-threads', str(threads),
                 '--spec-draft-threads-batch', str(batch_threads)]
        if cuda:
            args += ['--spec-draft-type-k', kv, '--spec-draft-type-v', kv]
    else:
        args += ['--spec-type', 'none']
    return args


class _UnixHTTP(HTTPConnection):
    def __init__(self, path, timeout, peer=None):
        super().__init__('localhost', timeout=timeout)
        self.path = path
        self.peer = peer

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(os.fspath(self.path))
        if self.peer is not None:
            creds = self.sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize('iII'))
            if struct.unpack('iII', creds)[:2] != (self.peer, os.geteuid()):
                raise RuntimeError('unexpected Unix server peer')


def _request(sock, method, path, payload, timeout, peer=None):
    # One connection per call: callers submit both slots concurrently.
    with closing(_UnixHTTP(sock, timeout, peer)) as conn:
        conn.request(method, path, payload, {'Content-Type': 'application/json'})
        with conn.getresponse() as response:
            if method == 'GET' and response.status == 503:  # model still loading
                return None
            if response.status != 200:
                raise RuntimeError(f'{method} {path}: HTTP {response.status}')
            return json.load(response)


@dataclass(frozen=True)
class _Post:
    sock: Path
    pid: int
    request_timeout: float = 3600
    verify_peer: bool = False

    def __call__(self, path, body):
        payload = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
        return _request(self.sock, 'POST', path, payload, self.request_timeout,
                        self.pid if self.verify_peer else None)


def _check_slots(rows, slots, window, mode):
    if not isinstance(rows, list) or len(rows) != slots:
        raise RuntimeError('wrong slot count')
    # b13559 can keep serving without speculation after draft initialization fails.
    for i, row in enumerate(rows):
        if (not isinstance(row, dict) or row.get('id') != i or row.get('n_ctx') != window
                or row.get('is_processing') is not False or row.get('speculative') is not (mode != 'plain')):
            raise RuntimeError(f'unexpected slot {i} capacity, activity or speculation state')


def _ready(proc, sock, slots, window, mode):
    deadline = time.monotonic() + 180
    while (remaining := deadline - time.monotonic()) > 0:
        if proc.poll() is not None:
            raise RuntimeError(f'llama-server exited {proc.returncode} during startup; see server.log')
        try:
            rows = _request(sock, 'GET', '/slots', None, min(5, remaining))
        except (FileNotFoundError, ConnectionRefusedError):  # before bind/listen
            rows = None
        if rows is not None:
            _check_slots(rows, slots, window, mode)
            return
        time.sleep(0.2)
    raise TimeoutError('llama-server startup timed out; see server.log')


def _environment(exe, work):
    return {'PATH': os.defpath, 'HOME': str(work), 'LD_LIBRARY_PATH': str(exe.parent),
            'CUDA_VISIBLE_DEVICES': ''}


def _private_dir(work):
    info = work.lstat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o700 or any(work.iterdir())):
        raise ValueError('expected an empty, owned 0700 work directory')
    return info


@contextmanager
def server(exe: Path, weights: Path, work: Path, *, slots, window, mode, threads,
           batch_threads, draft_max, kv='q8_0', target='glimmer', loading='auto',
           cache_prompt=False, ubatch=512, request_timeout=3600):
    """Yield a concurrent JSON POST client; retain only the private server log for review."""
    exe, work = exe.absolute(), work.absolute()
    _private_dir(work)
    args = argv(exe, weights, work, slots=slots, window=window, mode=mode, threads=threads,
                batch_threads=batch_threads, draft_max=draft_max, kv=kv, target=target,
                loading=loading, cache_prompt=cache_prompt, ubatch=ubatch)
    sock = work / SOCKET
    fd = os.open(work / 'server.log', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, 'wb') as log:
        proc = subprocess.Popen(args, cwd=work, env=_environment(exe, work), start_new_session=True,
                                umask=0o077, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    try:
        _ready(proc, sock, slots, window, mode)
        yield _Post(sock, proc.pid, request_timeout)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        sock.unlink(missing_ok=True)
