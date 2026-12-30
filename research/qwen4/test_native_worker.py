from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import native_boundary as boundary
import native_worker as worker


class RowsTest(unittest.TestCase):
    def test_multiple_objects(self):
        self.assertEqual(worker._rows(b'{"text":"D"}\n{"ids":[1]}\n', 2),
                         [{'text': 'D'}, {'ids': [1]}])

    def test_rejects_duplicate_keys_at_any_depth(self):
        for payload in (b'{"x":1,"x":2}\n', b'{"nested":{"x":1,"x":2}}\n'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                worker._rows(payload, 1)

    def test_rejects_bad_evidence(self):
        for payload, count in ((b'{}\n', 2), (b'{}', 1), (b'[]\n', 1),
                               (b'{"x":NaN}\n', 1), (b'{}\n{}\n', 1),
                               (b'{broken}\n', 1)):
            with self.subTest(payload=payload, count=count), self.assertRaises(ValueError):
                worker._rows(payload, count)


class ReceiveTest(unittest.TestCase):
    class Stream:
        def fileno(self):
            return 7

    class Process:
        stdout = None

    def receive(self, chunks, marker=b'D', rows=2, limit=100):
        proc = self.Process()
        proc.stdout = self.Stream()
        seen = []
        with patch.object(worker.select, 'select', return_value=([proc.stdout], [], [])), \
             patch.object(worker.os, 'read', side_effect=chunks):
            result = worker._receive(proc, marker, limit, rows, 10, lambda: seen.append(1), lambda: 0)
        self.assertTrue(seen)
        return result

    def test_split_multiple_rows_and_marker(self):
        self.assertEqual(self.receive([b'{"x":"D"}\n', b'{}\n', b'D']), b'{"x":"D"}\n{}\n')

    def test_rejects_extra_rows_before_grant(self):
        with self.assertRaises(ValueError):
            self.receive([b'{}\n{}\n{}\nD'])

    def test_rejects_early_exit(self):
        with self.assertRaises(EOFError):
            self.receive([b'{}\n', b''])

    def test_rejects_oversize(self):
        with self.assertRaises(ValueError):
            self.receive([b'123456'], limit=4)

    def test_rejects_bad_checkpoint(self):
        with self.assertRaises(ValueError):
            self.receive([b'RG'], marker=b'R', limit=0)

    def test_timeout(self):
        proc = self.Process()
        proc.stdout = self.Stream()
        with self.assertRaises(TimeoutError):
            worker._receive(proc, b'R', 0, 1, 0, lambda: None, lambda: 0)


class ArmFolderTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        work = self.root/'comparison'
        work.mkdir(mode=0o700)
        requests = self.root/'requests.json'
        requests.touch(mode=0o600)
        self.binary = self.root/'infer-reference'
        self.sha = '1'*64
        spec = dict(source='2'*40, binary=self.sha, model='3'*64, policy='4'*64, context=262144,
                    residency=[[] for _ in range(40)], requests=[dict(prompt_ids=[1], max_tokens=1)]*5)
        base = ['--requests-file', str(requests), '--guarded']
        self.diagnostic_spec = dict(spec, binary='5'*64, policy='6'*64)
        plan = dict(track='native-parity', issue=201, argv=base,
                    diagnostic=dict(specs={'A1': spec, 'B1': self.diagnostic_spec}))
        self.window = SimpleNamespace(run=self.root, work=work, plan=plan, pending_unit=None)
        self.folder = work/'A1'
        self.argv = [*base, '--boundary-file', str(self.folder/'boundary.jsonl'),
                     '--boundary-id', boundary.binding_id(spec)]

    def create(self, **overrides):
        args = dict(window=self.window, binary=self.binary, argv=self.argv, binary_sha=self.sha, rows=5, arm='A1')
        return worker._arm_folder(**(args | overrides))

    def test_existing_arm_cannot_be_reopened(self):
        folder = self.create()
        sentinel = folder/'boundary.jsonl'
        sentinel.touch()
        with self.assertRaises(FileExistsError):
            self.create()
        self.assertTrue(sentinel.is_file())

    def test_diagnostic_has_a_distinct_binary_and_capture(self):
        folder = self.window.work/'B1'
        argv = [*self.argv[:-3], str(folder/'boundary.jsonl'), '--boundary-id',
                boundary.binding_id(self.diagnostic_spec)]
        self.assertEqual(self.create(binary=self.root/'infer-diagnostic', argv=argv,
                                     binary_sha=self.diagnostic_spec['binary'], arm='B1'), folder)

    def test_rejects_redirected_arm_inputs(self):
        for overrides in (dict(binary=self.root/'infer-diagnostic'), dict(binary_sha='0'*64),
                          dict(argv=[*self.argv[:-3], str(self.root/'boundary.jsonl'), *self.argv[-2:]]),
                          dict(argv=[*self.argv[:-1], '0'*64])):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.create(**overrides)
        self.assertFalse(self.folder.exists())

    def test_rejects_symlinked_comparison_directory(self):
        elsewhere = self.root/'elsewhere'
        self.window.work.rename(elsewhere)
        self.window.work.symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.create()
        self.assertFalse((elsewhere/'A1').exists())


if __name__ == '__main__':
    unittest.main()
