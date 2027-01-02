"""Exercise the local Glimmer admission boundary without starting a server."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


SCRIPTS = Path(__file__).resolve().parent
SOLO = 'glimmer-30b-dflash-256k'
DUO = 'glimmer-30b-ngram-2x256k'


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class GlimmerPickerTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.umask, os.umask(0o077))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name).resolve()
        with patch.dict(os.environ, INFER_DATA_DIR=str(self.data)):
            self.lib = load('picker_library')
            with patch.dict(sys.modules, picker_library=self.lib):
                self.native = load('picker_local_native')
                self.worker = load('picker-local')

    def install(self):
        lib = self.lib
        lib.GLIMMER_TARGET.parent.mkdir(parents=True, mode=0o700)
        paths = [lib.GLIMMER_TARGET, lib.GLIMMER_DRAFT]
        for directory, names in lib._GLIMMER_LIBS.items():
            directory.mkdir(parents=True, mode=0o700)
            paths.extend(directory / name for name in names)
        for name, target in lib._GLIMMER_LINKS.items():
            (lib.GLIMMER_LLAMA / name).symlink_to(target)
        files = {}
        for path in paths:
            path.write_bytes(b'fixture')
            path.chmod(0o500 if path.name == 'llama-server' else 0o400)
            st = path.stat()
            files[str(path.relative_to(lib._GLIMMER))] = dict(
                sha256=lib._GLIMMER_PINS.get(path, 'a' * 64), bytes=st.st_size, dev=st.st_dev,
                ino=st.st_ino, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns)
        self.receipt = lib.GLIMMER_RUNTIME / 'verified.json'
        self.receipt.write_text(json.dumps(dict(version='b13559', verified=True, files=files)))
        self.receipt.chmod(0o400)
        for directory in (lib.GLIMMER_RUNTIME, *lib._GLIMMER_LIBS):
            directory.chmod(0o500)
            self.addCleanup(directory.chmod, 0o700)

    def test_only_solo_needs_drafter_both_need_pinned_target(self):
        self.install()
        self.assertTrue(self.lib.local_available(SOLO))
        self.lib.GLIMMER_DRAFT.unlink()
        self.assertTrue(self.lib.local_available(DUO))
        self.assertFalse(self.lib.local_available(SOLO))
        receipt = json.loads(self.receipt.read_text())
        receipt['files']['weights/' + self.lib.GLIMMER_TARGET.name]['sha256'] = '0' * 64
        self.receipt.chmod(0o600)
        self.receipt.write_text(json.dumps(receipt))
        self.receipt.chmod(0o400)
        self.assertFalse(self.lib.local_available(DUO))

    def test_same_size_library_replacement_fails_preflight(self):
        self.install()
        lib = self.lib.GLIMMER_CUDA / 'libcudart.so.12'
        replacement = self.data / 'replacement'
        replacement.write_bytes(b'changed')
        replacement.chmod(0o400)
        os.utime(replacement, ns=(lib.stat().st_atime_ns, lib.stat().st_mtime_ns))
        lib.parent.chmod(0o700)
        replacement.replace(lib)
        lib.parent.chmod(0o500)
        with self.assertRaises(FileNotFoundError):
            self.native.preflight(DUO)

    def test_extra_plugin_and_redirected_soname_are_not_admitted(self):
        self.install()
        directory = self.lib.GLIMMER_LLAMA
        plugin = directory / 'libggml-cpu-extra.so'
        directory.chmod(0o700)
        plugin.symlink_to('libggml-cpu-x64.so')
        directory.chmod(0o500)
        self.assertFalse(self.lib.local_available(SOLO))
        directory.chmod(0o700)
        plugin.unlink()
        alias = directory / 'libllama.so.1'
        alias.unlink()
        alias.symlink_to('libggml.so.1')
        directory.chmod(0o500)
        self.assertFalse(self.lib.local_available(SOLO))

    def test_private_launch_uses_selected_pool_and_no_inherited_loader_paths(self):
        self.install()
        work = self.data / 'work'
        work.mkdir(mode=0o700)
        key = 'private-test-line'
        with patch.dict(os.environ, GGML_BACKEND_PATH=str(work), LD_PRELOAD=str(work), QWEN4_TRIAL_ARM='invalid'), \
             patch.object(os, 'chdir') as chdir, patch.object(os, 'execve', side_effect=SystemExit) as execute:
            with self.assertRaises(ValueError):
                self.native.launch(SOLO, '#' + key, work)
            for model, pool, spec in ((SOLO, '262144', 'draft-dflash2'), (DUO, '524288', 'ngram-simple')):
                with self.assertRaises(SystemExit):
                    self.native.launch(model, key, work)
                exe, args, env = execute.call_args.args
                self.assertEqual(exe, self.lib.GLIMMER_LLAMA / 'llama-server')
                chdir.assert_called_with(exe.parent)
                self.assertEqual(env['LD_LIBRARY_PATH'], f'{exe.parent}:{self.lib.GLIMMER_CUDA}')
                self.assertTrue({'LD_PRELOAD', 'GGML_BACKEND_PATH', 'QWEN4_TRIAL_ARM'}.isdisjoint(env))
                self.assertNotIn(key, repr((args, env)))
                credential = Path(args[args.index('--api-key-file') + 1])
                self.assertEqual(credential.parent, work)
                self.assertEqual(credential.stat().st_mode & 0o777, 0o600)
                self.assertEqual(credential.read_text(), key + '\n')
                for flag, value in (('-a', model), ('-c', pool), ('--kv-unified-per-slot', '262144'),
                                    ('--spec-type', spec), ('--host', '127.0.0.1'), ('--port', '8080')):
                    self.assertEqual(args[args.index(flag) + 1], value)
                self.assertEqual('--spec-draft-model' in args, model == SOLO)
                self.assertIn('--no-webui', args)
                self.assertIn('--log-disable', args)

    def test_duo_accepts_unused_slot_not_silent_fallback_or_wrong_proposals(self):
        ready = self.worker._glimmer_slots_ready
        rows = [dict(id=i, n_ctx=262144, is_processing=False, speculative=True) for i in range(2)]
        self.assertFalse(ready(DUO, rows))
        rows[1]['params'] = {'speculative.types': 'none,ngram-simple'}
        self.assertTrue(ready(DUO, rows))
        for changed in (dict(id=1), dict(n_ctx=524288), dict(is_processing=True), dict(speculative=False),
                        dict(params={'speculative.types': 'none,draft-dflash2'})):
            self.assertFalse(ready(DUO, [dict(rows[0], **changed), rows[1]]))


if __name__ == '__main__':
    unittest.main()
