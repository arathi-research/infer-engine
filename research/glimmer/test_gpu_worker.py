"""Offline b13559 and exclusive-worker edges. No host configuration or GPU needed."""
import os
from pathlib import Path
import socket
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gpu_worker as gpu
import runtime


EXE = Path('/build/llama-b13559/llama-server')
LIB = Path('/build/cudart-llama-b13559-bin-ubuntu-cuda-12.8-x64')
WEIGHTS = Path('/weights')


def command(slots, window, mode, lifetime=60, work=Path('/trial')):
    return gpu._command('trial.service', work, EXE, LIB, WEIGHTS, slots, window, mode, lifetime)


def load(name, layers):
    return (f"impl: file '/weights/{name}' opened with direct I/O (alignment: 4096 bytes)\n"
            'load_tensors: loading model tensors, this can take a while... (load_mode = dio)\n'
            f'load_tensors: offloaded {layers}/{layers} layers to GPU\n'
            'load_tensors:        CUDA0 model buffer size =  1123.50 MiB\n'
            'llama_context: flash_attn            = enabled\n'
            'llama_kv_cache:      CUDA0 KV buffer size =    12.50 MiB\n'
            'llama_kv_cache: size = 12.50 MiB (512 cells, 1 layers, 1/1 seqs), '
            'K (q8_0):    6.25 MiB, V (q8_0):    6.25 MiB\n').encode()


TARGET = load(runtime.TARGET, 53)
DRAFT = load(runtime.DRAFT, 5)
TRAINED = (b"draft: adding speculative implementation 'draft-dflash2'\n"
           b'draft: - n_max=15, n_min=0, p_min=0.00\ndraft: - block_size=16, mask_token_id=1, n_extract=2\n')
NGRAM = b"spec: adding speculative implementation 'ngram-simple'\nspec: - size_n=4, size_m=8, min_hits=1\n"


class Profiles(unittest.TestCase):
    def test_only_fixed_profiles_and_private_endpoint(self):
        for profile in ((1, 262144, 'ngram'), (1, 131072, 'dflash'), (2, 262144, 'dflash'),
                        (4, 262144, 'ngram'), (True, 262144, 'dflash'), (2, 262144, 'plain')):
            with self.subTest(profile=profile), self.assertRaises(ValueError):
                command(*profile)
        for lifetime in (0, -1, True, float('nan'), float('inf'), 3601):
            with self.subTest(lifetime=lifetime), self.assertRaises(ValueError):
                command(1, 262144, 'dflash', lifetime)
        for path in ('/tmp/a,localhost', '/tmp/%h', '/tmp/x:y', '/tmp/'+'w'*100):
            with self.subTest(path=path), self.assertRaises(ValueError):
                command(2, 262144, 'ngram', work=Path(path))

    def test_pool_is_not_a_single_slot_and_draft_is_not_cpu(self):
        for slots, window, mode in ((4, 131072, 'ngram'), (2, 262144, 'ngram'), (1, 262144, 'dflash')):
            with self.subTest(slots=slots):
                cmd, args, env = command(slots, window, mode)
                def value(flag):
                    return args[args.index(flag)+1]
                self.assertEqual(value('--host'), '/trial/server.sock')
                self.assertEqual(int(value('-c')), slots*window)
                self.assertEqual(int(value('--kv-unified-per-slot')), window)
                self.assertEqual((value('--device'), value('-ngl'), value('--fit')), ('CUDA0', 'all', 'off'))
                self.assertEqual((value('--cache-type-k'), value('--cache-type-v')), ('q8_0', 'q8_0'))
                self.assertEqual((value('--cache-ram'), value('--load-mode'), value('--flash-attn')), ('0', 'dio', 'on'))
                for flag in ('--cache-prompt', '--no-cache-idle-slots', '--no-context-shift', '--no-kv-unified'):
                    self.assertIn(flag, args)
                for flag in ('--no-kv-offload', '--no-op-offload', '--port'):
                    self.assertNotIn(flag, args)
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '0')
                self.assertEqual(env['LD_LIBRARY_PATH'].split(':'), [str(EXE.parent), str(LIB)])
                for prop in ('MemoryMax=53G', 'MemorySwapMax=0', 'KillMode=control-group', 'RuntimeMaxSec=60'):
                    self.assertIn('--property='+prop, cmd)
                if mode == 'dflash':
                    self.assertEqual((value('--spec-draft-ngl'), value('--spec-draft-device')), ('all', 'CUDA0'))
                    self.assertEqual((value('--spec-draft-type-k'), value('--spec-draft-type-v')), ('q8_0', 'q8_0'))
                    self.assertEqual(value('--spec-draft-n-max'), '15')
                else:
                    self.assertNotIn('--spec-draft-model', args)
                    self.assertEqual((value('--spec-ngram-simple-size-n'), value('--spec-ngram-simple-size-m')), ('4', '8'))

    def test_draft_needs_its_own_cuda_buffers_layers_and_trained_driver(self):
        self.assertEqual(gpu._placement(TARGET+DRAFT+TRAINED, 'dflash'), [53, 5])
        for bad in (DRAFT.replace(b'5/5', b'4/5'), DRAFT.replace(b'CUDA0 model', b'CPU model'),
                    DRAFT.replace(b'CUDA0 KV', b'CPU KV'), DRAFT.replace(b'q8_0', b'f16'),
                    DRAFT.replace(b'enabled', b'disabled'), DRAFT.replace(b'direct I/O', b'buffered I/O'),
                    TARGET, b''):
            with self.subTest(draft=bad), self.assertRaises(RuntimeError):
                gpu._placement(TARGET+bad+TRAINED, 'dflash')
        for spec in (NGRAM, TRAINED.replace(b'dflash2', b'dflash'), TRAINED.replace(b'16', b'8'), TRAINED+TRAINED):
            with self.subTest(spec=spec), self.assertRaises(RuntimeError):
                gpu._placement(TARGET+DRAFT+spec, 'dflash')
        self.assertEqual(gpu._placement(TARGET+NGRAM, 'ngram'), [53])
        with self.assertRaises(gpu._Mismatch):
            gpu._placement(TARGET+NGRAM.replace(b'size_m=8', b'size_m=4'), 'ngram')

    def test_busy_or_unidentified_slot_is_not_a_skippable_profile(self):
        row = dict(id=0, n_ctx=262144, speculative=True, is_processing=False)
        for change in (dict(id=False), dict(is_processing=True), dict(speculative=None)):
            with self.subTest(change=change), self.assertRaises(RuntimeError) as error:
                gpu._slots([row | change], 1, 262144, 'dflash')
            self.assertNotIsInstance(error.exception, gpu._Mismatch)
        for change in (dict(n_ctx=131072), dict(speculative=False)):
            with self.subTest(change=change), self.assertRaises(gpu._Mismatch):
                gpu._slots([row | change], 1, 262144, 'dflash')


class PrivateSocket(unittest.TestCase):
    def test_listener_must_belong_to_main_pid_and_stay_private(self):
        with tempfile.TemporaryDirectory() as work, socket.socket(socket.AF_UNIX) as listener:
            sock = Path(work)/runtime.SOCKET
            listener.bind(str(sock))
            sock.chmod(0o700)
            listener.listen()
            identity, fd, inode = gpu._listener(sock, os.getpid())
            self.assertEqual(identity, (sock.stat().st_dev, sock.stat().st_ino))
            self.assertEqual(os.readlink(fd), f'socket:[{inode}]')
            sock.chmod(0o777)
            with self.assertRaisesRegex(RuntimeError, 'unsafe'):
                gpu._listener(sock, os.getpid())

    def test_unrelated_gpu_or_duplicate_listener_never_passes(self):
        for sockets, pids, ready in (([{'pid': 19}], [19], True), ([], [20], False),
                                     ([], [19, 20], True), ([], [], True)):
            with self.subTest(pids=pids, ready=ready), self.assertRaises(RuntimeError):
                gpu._inventory(sockets, pids, 19, ready)


def need(ok, reason):
    if not ok:
        raise RuntimeError(reason)


class Guard(unittest.TestCase):
    def setUp(self):
        work = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.row = dict(mem_available_bytes=52 << 30, gpu_free_mib=1536, pswpin=7, pswpout=9, oom_kill=0)
        self.unit = dict(ActiveState='inactive')
        self.api = SimpleNamespace(LOCAL_UNIT='trial.service')
        self.events = []
        self.h = SimpleNamespace(
            TrialRuntime=lambda: self.api, need=need, D=work, now=lambda: 10,
            rt=SimpleNamespace(memory_sample=lambda: self.row, boot_id=lambda: 'boot'),
            guard=SimpleNamespace(units=lambda name: {name: self.unit}),
            hr=SimpleNamespace(assert_switch_lease=lambda rt, retained: need(retained, 'missing lease'),
                               settle_count=lambda count, clean: count+1 if clean else 0),
            unowned=lambda api: self.events.append('inactive'), clients=lambda: self.events.append('quiet'),
            settle=lambda api, owner, receipt, start: self.events.append(('settled', owner, start)),
            release=lambda api, owner, receipt: self.events.append(('released', owner)),
            same_owner=lambda unit, owner: need(unit['InvocationID'] == owner['invocation'], 'replaced'))
        host = SimpleNamespace(check=lambda: self.events.append('host'))
        self.trial = gpu._Trial(self.h, host, work, EXE, LIB, WEIGHTS, 1, 262144, 'dflash', 60)
        self.trial.boot, self.trial.started = 'boot', 1

    def test_prebind_exec_failure_needs_ten_consecutive_quiet_samples(self):
        rows = [self.row]*3 + [self.row | dict(mem_available_bytes=51 << 30)] + [self.row]*10
        with patch.object(self.h.rt, 'memory_sample', side_effect=rows), patch.object(gpu.time, 'sleep'):
            self.trial.release()
        self.assertEqual(self.events.count('quiet'), 14)
        self.assertTrue(self.trial.evidence['drained'])
        self.assertFalse(any(isinstance(e, tuple) for e in self.events))

    def test_pre_stop_floor_failure_still_releases_owned_unit_exactly_once(self):
        owner = self.trial.owner = dict(invocation='a'*32, group='/trial')
        self.trial.pid, self.trial.start_tick = 19, 42
        self.unit.update(ActiveState='active', InvocationID=owner['invocation'], MainPID='19')
        self.h.guard.procstat = lambda pid: (42, 0)
        self.h.guard.pidgroup = lambda pid: owner['group']
        self.row['gpu_free_mib'] = 1535
        with patch.object(gpu.shutil, 'disk_usage', return_value=SimpleNamespace(free=16 << 30)):
            self.trial.release()
            self.trial.release()
        self.assertEqual(self.events, [('released', owner)])
        self.assertEqual(str(self.trial.release_error), 'CUDA worker resource floor')
        self.assertTrue(self.trial.evidence['drained'])

    def test_disappeared_bound_service_requires_invocation_settle_and_is_fatal(self):
        owner = self.trial.owner = dict(invocation='a'*32)
        self.trial.release()
        self.assertEqual(self.events, ['inactive', ('settled', owner, 1)])
        self.assertIsInstance(self.trial.release_error, RuntimeError)
        self.assertTrue(self.trial.evidence['drained'])

    def test_refuse_replacement_without_stopping_or_unlinking_it(self):
        self.unit.update(ActiveState='active', InvocationID='b'*32)
        self.trial.owner = dict(invocation='a'*32)
        self.trial.sock.touch()
        self.trial.release()
        self.assertEqual(str(self.trial.release_error), 'replaced')
        self.assertFalse(self.events)
        self.assertTrue(self.trial.sock.exists())
        self.assertFalse(self.trial.evidence['drained'])

    def test_floors_and_cumulative_host_counters(self):
        with patch.object(gpu.shutil, 'disk_usage', return_value=SimpleNamespace(free=16 << 30)) as disk:
            self.trial._resources()
            for k, value in (('mem_available_bytes', (8 << 30)-1), ('gpu_free_mib', 1535),
                             ('pswpin', 8), ('pswpout', 10), ('oom_kill', 1)):
                with self.subTest(key=k), patch.dict(self.row, {k: value}), self.assertRaises(RuntimeError):
                    self.trial._resources()
            disk.return_value.free -= 1
            with self.assertRaises(RuntimeError):
                self.trial._resources()
        self.assertEqual(self.trial.evidence['gpu_free_min_mib'], 1535)
        self.assertEqual(self.trial.evidence['mem_available_min'], (8 << 30)-1)


if __name__ == '__main__':
    unittest.main()
