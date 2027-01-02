import os
from pathlib import Path
import socket
import stat
import sys
import tempfile
import unittest

import runtime


EXE = Path('/build/bin/llama-server')
WEIGHTS = Path('/weights')
WORK = Path('/trial')
OPTIONS = dict(slots=2, window=8192, threads=8, batch_threads=16, draft_max=16)


def command(mode, work=WORK, **changes):
    return runtime.argv(EXE, WEIGHTS, work, mode=mode, **(OPTIONS | changes))


def value(args, option):
    return args[args.index(option) + 1]


class RuntimeTest(unittest.TestCase):
    def test_isolation_and_per_slot_context(self):
        for mode in ('plain', 'ngram', 'dflash'):
            with self.subTest(mode=mode):
                args = command(mode, kv='f16')
                self.assertEqual(args.count('--host'), 1)
                self.assertEqual(Path(value(args, '--host')), WORK / 'server.sock')
                self.assertNotIn('--port', args)
                self.assertEqual(value(args, '--device'), 'none')
                self.assertEqual(value(args, '-ngl'), '0')
                self.assertEqual(value(args, '--cache-ram'), '0')
                for flag in ('--offline', '--no-webui', '--no-cache-prompt', '--no-context-shift',
                             '--no-kv-offload', '--no-op-offload', '--slots', '--no-kv-unified'):
                    self.assertIn(flag, args)
                self.assertEqual(value(args, '-np'), '2')
                self.assertEqual(value(args, '-c'), '16384')
                self.assertEqual(value(args, '--kv-unified-per-slot'), '8192')
                self.assertEqual(value(args, '--cache-type-k'), 'f16')
                self.assertEqual(value(args, '--cache-type-v'), 'f16')
        self.assertEqual(value(command('plain', slots=1), '-c'), '8192')
        self.assertNotIn('--spec-draft-model', command('plain'))

    def test_prompt_reuse_never_enables_a_separate_ram_cache(self):
        args = command('ngram', cache_prompt=True)
        self.assertIn('--cache-prompt', args)
        self.assertNotIn('--no-cache-prompt', args)
        self.assertIn('--no-cache-idle-slots', args)
        self.assertEqual(value(args, '--cache-ram'), '0')

    def test_reference_uses_lazy_first_shard_only_for_qwen(self):
        for mode in ('plain', 'ngram'):
            with self.subTest(mode=mode):
                args = command(mode, target='qwen4-iq4-xs')
                self.assertEqual(value(args, '--alias'), 'qwen4-iq4-xs')
                self.assertEqual(Path(value(args, '--model')),
                                 WEIGHTS / 'Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf')
                self.assertEqual(value(args, '--load-mode'), 'mmap')
                self.assertEqual(value(args, '--lazy-mode'), 'on')
                self.assertNotIn('--spec-draft-model', args)
                control = command(mode)
                self.assertEqual(value(control, '--alias'), 'glimmer')
                self.assertEqual(Path(value(control, '--model')),
                                 WEIGHTS / 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf')
                self.assertNotIn('--load-mode', control)
                self.assertNotIn('--lazy-mode', control)
                self.assertEqual(value(args, '--spec-type'), value(control, '--spec-type'))

    def test_reject_wrong_reference_or_incompatible_sidecar(self):
        with self.assertRaises(ValueError):
            command('plain', target='qwen4')
        with self.assertRaises(ValueError):
            command('dflash', target='qwen4-iq4-xs')

    def test_mmap_avoids_repack_without_losing_lazy_ple(self):
        for target in ('glimmer', 'qwen4-iq4-xs'):
            with self.subTest(target=target):
                args = command('ngram', loading='mmap', target=target)
                self.assertEqual(value(args, '--alias'), target)
                self.assertEqual(args.count('--load-mode'), 1)
                self.assertEqual(value(args, '--load-mode'), 'mmap')
                self.assertIn('--no-repack', args)
                self.assertNotIn('--no-repack', command('ngram', target=target))
                if target == 'qwen4-iq4-xs':
                    self.assertEqual(value(args, '--lazy-mode'), 'on')

    def test_direct_load_preserves_repack_and_draft(self):
        args = command('dflash', loading='dio')
        self.assertEqual(value(args, '--load-mode'), 'dio')
        self.assertEqual(value(args, '--lazy-mode'), 'off')
        self.assertNotIn('--no-repack', args)
        self.assertEqual(value(args, '--spec-type'), 'draft-dflash2')
        self.assertEqual(value(args, '--alias'), 'glimmer')
        with self.assertRaises(ValueError):
            command('plain', loading='mlock')

    def test_direct_reference_does_not_force_the_embedding_table_resident(self):
        args = command('plain', target='qwen4-iq4-xs', loading='dio')
        self.assertEqual(value(args, '--load-mode'), 'dio')
        self.assertEqual(value(args, '--lazy-mode'), 'on')
        self.assertNotIn('--spec-draft-model', args)

    def test_history_local_ngram_proposal(self):
        args = command('ngram')
        self.assertEqual(value(args, '--spec-type'), 'ngram-simple')
        self.assertEqual(value(args, '--spec-ngram-simple-size-n'), '4')
        self.assertEqual(value(args, '--spec-ngram-simple-size-m'), '16')
        self.assertNotIn('--spec-draft-model', args)
        short = command('ngram', draft_max=2)
        self.assertEqual(value(short, '--spec-ngram-simple-size-m'), '2')
        self.assertLessEqual(int(value(short, '--spec-ngram-simple-size-n')), 2)
        with self.assertRaises(ValueError):
            command('ngram', draft_max=0)

    def test_dflash2_sidecar_is_cpu_only(self):
        args = command('dflash', draft_max=7)
        self.assertEqual(value(args, '--spec-type'), 'draft-dflash2')
        self.assertEqual(value(args, '--spec-draft-n-max'), '7')
        self.assertEqual(value(args, '--spec-draft-device'), 'none')
        self.assertEqual(value(args, '--spec-draft-ngl'), '0')
        self.assertEqual(Path(value(args, '--spec-draft-model')),
                         WEIGHTS / 'dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf')

    def test_lean_batch_bounds_both_models_without_shortening_slots(self):
        args = command('dflash', ubatch=128, window=32768)
        self.assertEqual(value(args, '--ubatch-size'), '128')
        self.assertEqual(value(args, '--spec-draft-n-ubatch'), '128')
        self.assertEqual(value(args, '-c'), '65536')
        self.assertEqual(value(args, '--kv-unified-per-slot'), '32768')
        with self.assertRaises(ValueError):
            command('plain', ubatch=0)

    def test_no_inherited_credentials_devices_or_server_overrides(self):
        env = runtime._environment(EXE, WORK)
        self.assertEqual(set(env), {'PATH', 'HOME', 'LD_LIBRARY_PATH', 'CUDA_VISIBLE_DEVICES'})
        self.assertEqual(env['HOME'], str(WORK))
        self.assertEqual(env['LD_LIBRARY_PATH'], str(EXE.parent))
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')

    def test_reject_csv_listeners_and_oversize_socket(self):
        for work in (Path('/tmp,0.0.0.0,extra'), WORK / ('x' * 108)):
            with self.subTest(work=work), self.assertRaises(ValueError):
                command('plain', work=work)

    def test_reject_shared_stale_or_symlink_workspace_before_launch(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            shared, stale, link = root / 'shared', root / 'stale', root / 'link'
            shared.mkdir()
            shared.chmod(0o755)
            stale.mkdir(mode=0o700)
            marker = stale / 'server.sock'
            marker.write_bytes(b'other run')
            private = root / 'private'
            private.mkdir(mode=0o700)
            link.symlink_to(private)
            for work in (shared, stale, link):
                with self.subTest(work=work), self.assertRaises(ValueError):
                    with runtime.server(EXE, WEIGHTS, work, mode='plain', **OPTIONS):
                        self.fail('accepted unsafe work directory')
            self.assertEqual(marker.read_bytes(), b'other run')
            self.assertEqual(list(private.iterdir()), [])

    def test_startup_exit_preserves_private_diagnostics(self):
        # The interpreter rejects --model immediately without opening a listener.
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            with self.assertRaisesRegex(RuntimeError, 'exited'):
                with runtime.server(Path(sys.executable), WEIGHTS, work, mode='plain', **OPTIONS):
                    self.fail('accepted a dead server')
            log = work / 'server.log'
            self.assertEqual(stat.S_IMODE(log.stat().st_mode), 0o600)
            self.assertIn(b'--model', log.read_bytes())
            self.assertFalse(os.path.lexists(work / 'server.sock'))

    def test_guarded_post_verifies_peer_before_sending_a_payload(self):
        with tempfile.TemporaryDirectory() as work, socket.socket(socket.AF_UNIX) as listener:
            sock = Path(work)/runtime.SOCKET
            listener.bind(str(sock))
            listener.listen()
            listener.settimeout(1)
            post = runtime._Post(sock, os.getpid()+1, 1, verify_peer=True)
            with self.assertRaisesRegex(RuntimeError, 'unexpected Unix server peer'):
                post('/completion', {'prompt': 'private'})
            with listener.accept()[0] as peer:
                peer.settimeout(1)
                self.assertEqual(peer.recv(1), b'')

    def test_refuse_wrong_capacity_and_silent_speculation_fallback(self):
        first = dict(id=0, n_ctx=8192, speculative=True, is_processing=False)
        second = first | {'id': 1}
        for rows in ([first], [first, first], [first, second | {'n_ctx': 4096}],
                     [first, second | {'speculative': False}], [first, second | {'is_processing': True}]):
            with self.subTest(rows=rows), self.assertRaises(RuntimeError):
                runtime._check_slots(rows, 2, 8192, 'dflash')


if __name__ == '__main__':
    unittest.main()
