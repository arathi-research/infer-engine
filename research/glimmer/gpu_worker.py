"""One fixed, private CUDA b13559 worker inside an existing deep256 handoff."""
from contextlib import contextmanager
import math
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import threading
import time

import runtime


class UnsupportedProfile(RuntimeError):
    """An otherwise healthy, fully released worker could not serve the requested profile."""


class _Mismatch(RuntimeError):
    """Internal only: not safe to continue until the final sample and release succeed."""


def _command(unit, work, exe, lib, weights, slots, window, mode, timeout):
    if (type(slots) is not int or type(window) is not int or (slots, window, mode) not in (
            (1, 262144, 'dflash'), (2, 262144, 'ngram'), (4, 131072, 'ngram'))):
        raise ValueError('unsupported Glimmer CUDA profile')
    if type(timeout) not in (int, float) or not 0 < timeout <= 3600:
        raise ValueError('expected a bounded worker lifetime')
    if (exe.parts[-2:] != ('llama-b13559', 'llama-server') or
            lib.name != 'cudart-llama-b13559-bin-ubuntu-cuda-12.8-x64' or
            any(not p.is_absolute() or p.resolve() != p or re.search(r'[\x00-\x1f%$:,"\']', str(p))
                for p in (exe, lib, weights, work))):
        raise ValueError('unsafe worker paths or wrong b13559 runtime')
    # -c is the total pool even with a per-slot cap. Keep the two caches
    # separate: prompt reuse in a slot does not require the RAM cache.
    argv = runtime._argv(exe, weights, work, slots=slots, window=window, mode=mode,
                         threads=8, batch_threads=16, draft_max=15 if mode == 'dflash' else 8,
                         kv='q8_0', target='glimmer', loading='dio', cache_prompt=True,
                         ubatch=128, cuda=True)
    env = dict(PATH='/usr/bin:/bin', HOME=str(work), LD_LIBRARY_PATH=f'{exe.parent}:{lib}',
               CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID', HF_HUB_OFFLINE='1')
    properties = ('Type=exec', 'KillMode=control-group', 'Restart=no', 'TimeoutStartSec=15',
                  'TimeoutStopSec=15', f'RuntimeMaxSec={math.ceil(timeout)}', 'MemoryMax=53G',
                  'MemorySwapMax=0', 'TasksMax=512', 'UMask=0077', 'LimitCORE=0',
                  'NoNewPrivileges=yes', 'RestrictAddressFamilies=AF_UNIX',
                  'StandardOutput=append:'+str(work/'server.log'), 'StandardError=inherit')
    cmd = ['systemd-run', '--user', '--quiet', '--collect', '--no-ask-password',
           '--expand-environment=no', '--unit='+unit, '--working-directory='+str(work),
           *('--property='+p for p in properties), '/usr/bin/env', '-i',
           *(k+'='+v for k, v in env.items()), *argv]
    return cmd, argv, env


def _placement(log, mode):
    # A CUDA process alone says nothing about where either model landed. Bind
    # each offload and KV record to its own model load, not a global count.
    models = (runtime.TARGET, runtime.DRAFT) if mode == 'dflash' else (runtime.TARGET,)
    sections = log.split(b'loading model tensors, this can take a while... (load_mode = dio)')[1:]
    if len(sections) != len(models) or b'Falling back to buffered I/O' in log:
        raise RuntimeError('missing direct model loads')
    layers = []
    for name, section in zip(models, sections):
        if os.fsencode('/'+name)+b"' opened with direct I/O" not in log:
            raise RuntimeError('unverified direct I/O')
        counts = re.findall(rb'offloaded (\d+)/(\d+) layers to GPU', section)
        if len(counts) != 1 or int(counts[0][1]) == 0:
            raise RuntimeError('ambiguous layer placement')
        actual, total = map(int, counts[0])
        if actual != total:
            raise _Mismatch('partial layer offload')
        model = re.findall(rb'CUDA0 model buffer size =\s*([0-9.]+) MiB', section)
        kv = re.findall(rb'(\S+) KV buffer size =\s*([0-9.]+) MiB', section)
        types = re.findall(rb'K \((\w+)\): [^\n]*?V \((\w+)\):', section)
        if not model or not kv or not types or not re.search(rb'flash_attn\s+= enabled\b', section):
            raise RuntimeError('missing CUDA model, KV or Flash Attention evidence')
        if (not any(float(n) > 0 for n in model) or any(device != b'CUDA0' or float(n) <= 0 for device, n in kv)
                or any(pair != (b'q8_0', b'q8_0') for pair in types)):
            raise _Mismatch('wrong CUDA buffer placement or KV type')
        layers.append(actual)
    implementations = re.findall(rb"adding speculative implementation '([^']+)'", log)
    if len(implementations) != 1:
        raise RuntimeError('ambiguous speculative initialization')
    if mode == 'dflash':
        if (implementations != [b'draft-dflash2'] or b'- block_size=16,' not in log or
                b'- n_max=15,' not in log or b'clamping to ' in log):
            raise _Mismatch('wrong trained DFlash-2 configuration')
    elif implementations != [b'ngram-simple'] or b'- size_n=4, size_m=8,' not in log:
        raise _Mismatch('wrong ngram configuration')
    return layers


def _socket_id(sock):
    st = sock.lstat()
    if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
        raise RuntimeError('unsafe private listener')
    return st.st_dev, st.st_ino


def _listener(sock, pid):
    # A socket's filesystem inode is not its kernel socket inode. Join the
    # listening (not accepted) endpoint to an FD of this exact MainPID.
    identity = _socket_id(sock)
    proc = Path('/proc', str(pid))
    name = os.fsencode(sock)
    with (proc/'net/unix').open('rb') as stream:
        inodes = [int(cols[6]) for line in stream if line.rstrip(b'\n').endswith(name)
                  and len(cols := line.rstrip(b'\n').split(None, 7)) == 8 and cols[7] == name
                  and cols[3:6] == [b'00010000', b'0001', b'01']]
    if len(inodes) == 1:
        for fd in (proc/'fd').iterdir():
            try:
                if os.readlink(fd) == f'socket:[{inodes[0]}]':
                    return identity, fd, inodes[0]
            except FileNotFoundError:  # an unrelated accepted connection closed
                continue
    raise RuntimeError('missing or foreign Unix listener')


def _inventory(sockets, pids, pid, loaded):
    if sockets or (pids and pids != [pid]) or (loaded and not pids):
        raise RuntimeError('foreign GPU or TCP listener, or missing CUDA worker')


def _slots(rows, slots, window, mode):
    if not (isinstance(rows, list) and len(rows) == slots and all(
            isinstance(row, dict) and type(row.get('id')) is int and row['id'] == i and
            type(row.get('n_ctx')) is int and type(row.get('speculative')) is bool and
            row.get('is_processing') is False for i, row in enumerate(rows))):
        raise RuntimeError('ambiguous or busy CUDA slots')
    try:
        runtime._check_slots(rows, slots, window, mode)
    except RuntimeError as exc:
        raise _Mismatch('unsupported slot capacity or speculation') from exc


class _Trial:
    def __init__(self, h, host, work, exe, lib, weights, slots, window, mode, timeout):
        self.h, self.host, self.work, self.exe = h, host, work, exe
        self.slots, self.window, self.mode, self.timeout = slots, window, mode, timeout
        self.api = h.TrialRuntime()
        self.unit = self.api.LOCAL_UNIT
        self.cmd, self.argv, self.env = _command(self.unit, work, exe, lib, weights, slots, window, mode, timeout)
        self.directory = runtime._private_dir(work)
        self.sock, self.log = work/runtime.SOCKET, work/'server.log'
        self.load_bytes = None
        self.owner = self.pid = self.listener = None
        self.failure = self.release_error = None
        self.stopping = self.loaded = False
        self.lock = threading.Lock()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._watch)
        self.evidence = dict(gpu_free_min_mib=None, mem_available_min=None, data_free_min=None,
                             peak_cgroup_bytes=0, samples=0, drained=False, error=None)

    def _unit(self):
        return self.h.guard.units(self.unit)[self.unit]

    def _bind(self, unit):
        h = self.h
        owner = dict(h.guard.binding(unit), boot=self.boot)
        pid = int(unit['MainPID'])
        info = self.api.unit_info(self.unit)
        h.same_owner(info, owner)
        h.need(info.get('Transient') == 'yes' and pid > 1 and h.guard.pidgroup(pid) == owner['group'],
               'not a private transient worker')
        start = h.guard.procstat(pid)[0]
        h.need(start >= self.first_tick, 'stale server process')
        proc = Path('/proc', str(pid))
        h.need(os.path.samestat((proc/'exe').stat(), self.binary) and (proc/'exe').resolve() == self.exe
               and (proc/'cmdline').read_bytes().split(b'\0') == self.expected_args, 'unbound private process')
        self.owner, self.pid, self.start_tick = owner, pid, start
        self._identity()

    def _identity(self):
        h, owner, pid = self.h, self.owner, self.pid
        unit = self._unit()
        h.same_owner(unit, owner)
        h.need(int(unit['MainPID']) == pid and h.guard.procstat(pid)[0] == self.start_tick
               and h.guard.pidgroup(pid) == owner['group'], 'worker process replaced')
        if self.listener:
            identity, fd, inode = self.listener
            h.need(_socket_id(self.sock) == identity and os.readlink(fd) == f'socket:[{inode}]',
                   'Unix listener replaced')

    def _check(self):
        self.host.check()
        self.h.need(not self.h.cancelled.is_set(), 'campaign interrupted')
        if self.failure:
            raise self.failure
        remaining = self.deadline - self.h.now()
        if remaining <= 0:
            raise TimeoutError('CUDA worker deadline')
        return remaining

    def _resources(self):
        h, evidence = self.h, self.evidence
        directory = self.work.lstat()
        h.need(os.path.samestat(self.directory, directory) and directory.st_uid == os.geteuid()
               and stat.S_IMODE(directory.st_mode) == 0o700, 'private work directory changed')
        row = h.rt.memory_sample()
        free = shutil.disk_usage(h.D).free
        for key, value in (('gpu_free_min_mib', row['gpu_free_mib']),
                           ('mem_available_min', row['mem_available_bytes']), ('data_free_min', free)):
            if evidence[key] is None or value < evidence[key]:
                evidence[key] = value
        evidence['samples'] += 1
        h.need(row['gpu_free_mib'] >= 1536 and row['mem_available_bytes'] >= 8 << 30 and free >= 16 << 30,
               'CUDA worker resource floor')
        counters = (row['pswpin'], row['pswpout'], row['oom_kill'])
        if evidence['samples'] == 1:
            self.baseline = counters
        h.need(counters == self.baseline and h.rt.boot_id() == self.boot, 'host swap, OOM or reboot')
        self.host.check()
        return row

    def _sample(self, *, before_stop=False):
        h = self.h
        row = self._resources()
        h.hr.assert_switch_lease(h.rt, retained=True)
        h._router_closed()
        h.clients()
        sockets, pids = h.hr.inventory(h.rt)
        if not self.stopping:
            self._check()
            if pids and not self.owner:  # systemd-run has not returned yet
                self._bind(self._unit())
            if self.owner:
                self._identity()
        _inventory(sockets, pids, self.pid, self.loaded and (before_stop or not self.stopping))
        if self.owner:
            cg = h.hr.group_stat(self.owner['group'], self.owner['invocation'], local_sandbox=True)
            if self.stopping and cg['status'] == 'gone':
                return
            self.guard_worker(cg, self.owner)
            h.floors(row, cg)
            peak = cg['memory.current']
            if before_stop or not self.stopping:
                path = h.guard.cgpath(self.owner['group'])
                h.need(int((path/'memory.max').read_text()) == 53 << 30, 'wrong worker memory cap')
                peak = int((path/'memory.peak').read_text())
            self.evidence['peak_cgroup_bytes'] = max(self.evidence['peak_cgroup_bytes'], peak)
            h.need(0 <= peak <= 53 << 30, 'CUDA cgroup above memory cap')
        now = h.now()
        h.need(now - self.last_sample <= 3, 'CUDA observer gap')
        self.last_sample = now

    def _watch(self):
        try:
            while not self.done.wait(.5):
                with self.lock:
                    self._sample()
        except Exception as exc:
            self.failure = exc
            # A POST or OMP stream can be blocked. Stop the attested unit now,
            # not after that call returns. The context joins this release.
            if self.owner:
                self.release()

    def admit(self):
        from deep256_nano_guard import worker as guard_worker
        self.guard_worker = guard_worker
        h = self.h
        h.hr.assert_switch_lease(h.rt, retained=True)
        h._router_closed()
        h.unowned(h.rt)
        h.clients()
        h.need(self.api.unit_info(self.unit)['LoadState'] == 'not-found', 'transient unit collision')
        self.boot = h.rt.boot_id()
        self.binary = self.exe.stat()
        self.expected_args = [*map(os.fsencode, self.argv), b'']
        with self.log.open('xb') as log:
            os.fchmod(log.fileno(), 0o600)
            self.log_id = os.fstat(log.fileno())
        self._resources()
        self.first_tick = h.hr.boot_tick()
        self.started = self.last_sample = h.now()
        self.deadline = self.started + self.timeout
        self._check()
        self.thread.start()

    def start(self):
        subprocess.run(self.cmd, check=True, timeout=min(20, self._check()), stdin=subprocess.DEVNULL)
        with self.lock:
            self._check()
            if not self.owner:
                self._bind(self._unit())
            self._sample()
        while True:
            try:
                rows = runtime._request(self.sock, 'GET', '/slots', None, min(2, self._check()), self.pid)
            except (FileNotFoundError, ConnectionRefusedError):
                if self.listener:
                    raise
            else:
                if not self.listener:
                    self.listener = _listener(self.sock, self.pid)
                if rows is not None:
                    self.attest(rows)
                    return runtime._Post(self.sock, self.pid, self._check(), verify_peer=True)
            time.sleep(.2)

    def attest(self, rows):
        h = self.h
        with self.lock:
            self._check()
            h.need(self.listener == _listener(self.sock, self.pid), 'Unix listener changed')
            self.loaded = True
            self._sample()
            h.same_owner(self.api.unit_info(self.unit), self.owner)
            proc = Path('/proc', str(self.pid))
            h.need((proc/'exe').resolve() == self.exe and os.path.samestat((proc/'exe').stat(), self.binary)
                   and (proc/'cmdline').read_bytes().split(b'\0') == self.expected_args,
                   'effective server executable or argv changed')
            env = (proc/'environ').read_bytes().split(b'\0')
            h.need(sorted(env) == sorted([*(os.fsencode(k+'='+v) for k, v in self.env.items()), b'']),
                   'effective server environment changed')
            # At the end, recheck only the pre-request portion. Never use
            # subsequent request text as evidence of a launch setting.
            with self.log.open('rb') as stream:
                info = os.fstat(stream.fileno())
                h.need(os.path.samestat(self.log_id, info), 'private server log changed')
                if self.load_bytes is None:
                    self.load_bytes = info.st_size
                h.need(0 < self.load_bytes <= 4 << 20 and info.st_size >= self.load_bytes, 'invalid startup log')
                log = stream.read(self.load_bytes)
            h.need(not h.guard.FLAGS.search(log), 'worker allocation or recovery error')
            _slots(rows, self.slots, self.window, self.mode)
            layout = f"n_slots = {self.slots}, n_ctx_slot = {self.window}, kv_unified = 'false'"
            h.need(layout.encode() in log, 'unverified slot-local KV layout')
            self.evidence['cuda_layers'] = _placement(log, self.mode)
            self._check()

    def _retire(self):
        if self.listener and os.path.lexists(self.sock):
            self.h.need(os.path.samestat(self.directory, self.work.lstat())
                        and _socket_id(self.sock) == self.listener[0], 'refusing foreign socket cleanup')
            self.sock.unlink()
        self.evidence['drained'] = True

    def _clean_samples(self):
        # A failed exec may have no invocation. Require the same ten
        # consecutive clean samples without inventing a stop receipt.
        h = self.h
        count, until = 0, h.now()+30
        while count < 10:
            h.need(h.now() < until, 'unbound CUDA release did not settle')
            h.unowned(self.api)
            h.clients()
            count = h.hr.settle_count(count, h.rt.memory_sample()['mem_available_bytes'] >= 52 << 30)
            if count < 10:
                time.sleep(1)

    def _drain(self):
        h = self.h
        h.hr.assert_switch_lease(h.rt, retained=True)
        until = h.now() + 15
        unit = self._unit()
        while unit['ActiveState'] not in ('active', 'inactive'):
            h.need(h.now() < until, 'unresolved CUDA unit')
            time.sleep(.2)
            unit = self._unit()
        receipt = self.work/'release.jsonl'
        if unit['ActiveState'] == 'active':
            if not self.owner:  # systemd-run timed out after starting the unit
                self._bind(unit)
            h.same_owner(unit, self.owner)
            try:
                self._identity()
                with self.lock:
                    self._sample(before_stop=True)
            finally:
                # Independently rechecks lease, invocation, boot and cgroup
                # inode before stopping. Never kill a process by name or PID.
                h.release(self.api, self.owner, receipt)
                self._retire()
            return
        h.unowned(self.api)
        if self.owner:
            try:
                h.settle(self.api, self.owner, receipt, self.started)
            except Exception:
                # A failed loader need not have the manager's clean-stop
                # receipt. Still drain it; never turn that failure into a pass.
                if not receipt.exists():
                    self._clean_samples()
                raise
            self._retire()
            raise RuntimeError('worker exited before controlled stop')
        self._clean_samples()
        self._retire()

    def release(self):
        with self.lock:
            if self.stopping:
                return
            self.stopping = True
        try:
            self._drain()
        except BaseException as exc:
            self.release_error = exc

    def close(self):
        self.release()
        self.done.set()
        self.thread.join()
        if self.release_error:
            raise self.release_error
        if self.failure:
            raise self.failure
        self._resources()
        self.h.need(not self.h.cancelled.is_set(), 'campaign interrupted')


@contextmanager
def worker(h, host, work, exe, lib, weights, *, slots, window, mode, timeout):
    """Yield the private client. The caller budgets stop and settle separately."""
    trial = _Trial(h, host, work, exe, lib, weights, slots, window, mode, timeout)
    try:
        trial.admit()
        try:
            try:
                post = trial.start()
            except _Mismatch as exc:
                # close() below overrides this only-skippable result on any
                # ownership, monitor or release failure. Later drift is fatal.
                raise UnsupportedProfile(str(exc)) from exc
            yield post
            rows = runtime._request(trial.sock, 'GET', '/slots', None, min(3, trial._check()), trial.pid)
            trial.attest(rows)
        finally:
            trial.close()
    except BaseException as exc:
        trial.evidence['error'] = type(exc).__name__
        raise
    finally:
        h.save(work/'safety.json', trial.evidence)
