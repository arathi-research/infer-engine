from hashlib import sha256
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

    def test_session_requires_all_thirteen_rows_before_done(self):
        payload = b'{}\n' * 13
        self.assertEqual(self.receive([payload, b'D'], rows=13), payload)
        for count in (5, 12, 14):
            with self.subTest(count=count), self.assertRaises(ValueError):
                self.receive([b'{}\n' * count + b'D'], rows=13)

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

    def test_legacy_arm_rejects_session_flag_and_row_count(self):
        for overrides in (dict(argv=[*self.argv, '--session-cache-mib', '512']),
                          dict(argv=[*self.argv, '--session-cache-mib=512']), dict(rows=13)):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.create(**overrides)

    def test_non_arm_worker_rejects_session_ticket_flag_and_row_count(self):
        def need(ok, reason):
            if not ok:
                raise ValueError(reason)

        self.binary.touch()
        argv = self.window.plan['argv']
        modules = dict(deep256_host=SimpleNamespace(need=need, now=None, guard=None),
                       deep256_campaign_device=SimpleNamespace(), deep256_nano_guard=SimpleNamespace())
        with patch.dict('sys.modules', modules):
            for track, args, rows, arm, reason in (
                    ('native-session', argv, 13, None, 'requires an arm'),
                    ('native-session', argv, 13, 'A1', 'requires a bound arm'),
                    ('native-repairs', argv, 13, None, 'requires an arm'),
                    ('native-repairs', argv, 13, 'A1', 'requires a bound arm'),
                    ('native-payback', argv, 13, None, 'requires an arm'),
                    ('native-payback', argv, 13, 'A1', 'requires a bound arm'),
                    ('native-gdn', argv, 13, None, 'requires an arm'),
                    ('native-gdn', argv, 13, 'A1', 'requires a bound arm'),
                    ('native-first', argv, 13, None, 'requires an arm'),
                    ('native-first', argv, 13, 'A1', 'requires a bound arm'),
                    ('native-qualify', argv, 13, None, 'requires an arm'),
                    ('native-qualify', argv, 13, 'A1', 'requires a bound arm'),
                    ('native-release', argv, 6, None, 'requires an arm'),
                    ('native-release', argv, 6, 'A1', 'requires a bound arm'),
                    ('native-cli', [*argv, '--session-probe=1'], 5, None, 'requires a bound arm'),
                    ('native-cli', [*argv, '--session-first=1'], 5, None, 'requires a bound arm'),
                    ('native-parity', [*argv, '--session-first'], 5, 'A1', 'requires a bound arm'),
                    ('native-cli', [*argv, '--session-gdn=device'], 5, None, 'requires a bound arm'),
                    ('native-parity', [*argv, '--session-gdn', 'host'], 5, 'A1', 'requires a bound arm'),
                    ('native-cli', [*argv, '--session-cache-mib', '512'], 5, None, 'requires a bound arm'),
                    ('native-cli', [*argv, '--session-cache-mib=512'], 5, None, 'requires a bound arm'),
                    ('native-parity', [*argv, '--session-cache-mib', '512'], 5, 'A1', 'requires a bound arm'),
                    ('native-cli', argv, 13, None, 'invalid native worker row count')):
                self.window.plan['track'] = track
                with self.subTest(track=track, rows=rows, arm=arm), self.assertRaisesRegex(ValueError, reason):
                    worker.run_worker(self.window, self.binary, args, self.sha, rows, arm=arm)

    def test_rejects_symlinked_comparison_directory(self):
        elsewhere = self.root/'elsewhere'
        self.window.work.rename(elsewhere)
        self.window.work.symlink_to(elsewhere, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.create()
        self.assertFalse((elsewhere/'A1').exists())


class SessionArmFolderTest(unittest.TestCase):
    def setUp(self):
        import native_session_plan as ticket
        import run_native_smoke as smoke

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        work = self.root/'comparison'
        work.mkdir(mode=0o700)
        self.binary = self.root/'infer-engine'
        self.sha = '1'*64
        cfg = dict(args=['--pack', str(self.root/'pack'), '--native', str(self.root/'weights'),
                         '--ple-gguf', str(self.root/'ple')])
        self.order = ('A1', 'B1', 'B2', 'A2')
        request = dict(owner='fixture', workspace='work', revision='rev', share='share', branch='branch',
                       prompt='Reply with the result of adding seven plus nine.', generation=1, cut=8, max_tokens=8)
        requests = {'A': [dict(request, op='split')] * 13, 'B': [dict(request, op='reuse')] * 13}
        inputs = {}
        for variant, batch in requests.items():
            path = self.root/f'requests-{variant}.json'
            smoke._durable(path, batch)
            inputs[str(path)] = dict(sha=sha256(path.read_bytes()).hexdigest())
        specs = {arm: dict(requests=[dict(prompt_ids=[1], max_tokens=8)] * 13) for arm in self.order}
        self.plan = dict(track='native-session', issue=205, run=str(self.root), cfg=cfg,
                         revision='2'*40, parent='3'*64, boot='example-boot', inputs=inputs,
                         binary_sha256=self.sha, program='4'*64, argv=smoke.worker_args(self.root, cfg),
                         diagnostic=dict(requests=requests, specs=specs))
        self.plan['bindings'] = ticket._arm_bindings(self.plan)
        self.window = SimpleNamespace(run=self.root, work=work, plan=self.plan, pending_unit=None)

    def args(self, arm):
        return [*self.plan['argv'][:-3], '--requests-file', str(self.root/f'requests-{arm[0]}.json'),
                '--guarded', '--session-cache-mib', '512']

    def create(self, arm='A1', **overrides):
        args = dict(window=self.window, binary=self.binary, argv=self.args(arm), binary_sha=self.sha,
                    rows=13, arm=arm)
        return worker._arm_folder(**(args | overrides))

    def test_all_arms_use_the_same_binary_and_variant_batch(self):
        for arm in self.order:
            with self.subTest(arm=arm):
                self.assertEqual(self.create(arm), self.window.work/arm)
        self.assertFalse((self.root/'requests.json').exists())

    def test_new_comparisons_cannot_borrow_an_earlier_session_grant(self):
        for track, issue in (('native-repairs', 213), ('native-payback', 215), ('native-gdn', 217),
                             ('native-first', 219), ('native-qualify', 221)):
            self.plan['track'] = track
            with self.subTest(track=track), self.assertRaises(ValueError):
                self.create()
            self.plan['issue'] = issue
            args = self.args('A1')
            if track in ('native-gdn', 'native-first', 'native-qualify'):
                with self.assertRaisesRegex(ValueError, 'unbound'):
                    self.create()
                args.extend(['--session-gdn', 'host'])
            if track in ('native-first', 'native-qualify'):
                args.append('--session-first')
            with self.subTest(issue=issue), self.assertRaises(RuntimeError):
                self.create(argv=args)
            self.assertFalse((self.window.work/'A1').exists())

    def test_rejects_unbound_requests_flags_binary_and_rows(self):
        argv = self.args('A1')
        for overrides in (dict(argv=self.args('B1')),
                          dict(argv=[*argv[:-4], str(self.window.work/'A1'/'requests-A.json'), *argv[-3:]]),
                          dict(argv=[*argv[:-1], '513']), dict(argv=argv[:-2]),
                          dict(argv=[*argv, '--session-gdn', 'host']),
                          dict(argv=[*argv, '--study-file', 'extra']), dict(binary=self.root/'infer-reference'),
                          dict(binary_sha='0'*64), dict(rows=5)):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                self.create(**overrides)
        self.assertFalse((self.window.work/'A1').exists())

    def test_rejects_swapped_file_contents_and_unsafe_request(self):
        a, b = (self.root/f'requests-{variant}.json' for variant in 'AB')
        moved = self.root/'moved'
        a.rename(moved)
        b.rename(a)
        moved.rename(b)
        with self.assertRaisesRegex(RuntimeError, 'request substitution'):
            self.create()
        a.unlink()
        a.symlink_to(b)
        with self.assertRaises(ValueError):
            self.create()
        self.assertFalse((self.window.work/'A1').exists())


if __name__ == '__main__':
    unittest.main()
