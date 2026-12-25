"""Synthetic private files only. No host guard, deployment or device dependency."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import deep256_panel as panel
import deep256_replay_fixture as fixture
import deep256_worker as worker
from deep256_panel import Invalid, digest


BUILD, RECIPE, NONCE = map(digest, ('build', 'recipe', 'worker'))
DELTA = dict(component='k', layer=3, position=20016, byte=2)


def branch_b():
    shared = tuple(range(fixture.SPLIT))
    a, b = ('prefix-a', shared + (17,) * 33), ('prefix-b', shared + (19,) * 33)
    branches = {'branch-' + label: [hashlib.sha256(text.encode()).hexdigest(), len(ids)]
                for label, (text, ids) in (('a', a), ('b', b))}
    return fixture._bind(branches, a, b, ('prefix', shared))


class WorkerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = branch_b()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()

    def put(self, name, data):
        path = self.root/name
        path.write_text(data if isinstance(data, str) else json.dumps(data))
        path.chmod(0o600)
        return path

    def test_exact_native_input_new_private_directory_only(self):
        f = self.fixture
        worker.prepare(self.root, 'S1', f, BUILD, RECIPE, NONCE)
        path = self.root/'input.txt'
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        header = f'replay31-v1 S1 {NONCE} {f.fixture_sha256} {BUILD} {RECIPE} {f.render_sha256} {digest(f.ids)}'
        expected = (header + '\n' + ' '.join(map(str, f.ids)) + '\n').encode()
        self.assertEqual(worker.input_sha(self.root), hashlib.sha256(expected).hexdigest())
        with self.assertRaises(Invalid):
            worker.prepare(self.root, 'R', f, BUILD, RECIPE, NONCE)
        self.assertEqual(path.read_bytes(), expected)

    def test_reject_stale_binding_before_publishing_ids(self):
        f = self.fixture
        for change in (dict(ids=f.ids[:-1]), dict(ids=f.ids[:-1] + (18,)), dict(render='prefix-a'),
                       dict(split=f.split + 1), dict(suffix_sha256=digest('other'))):
            with self.assertRaises(Invalid):
                worker.prepare(self.root, 'C1', replace(f, **change), BUILD, RECIPE, NONCE)
            self.assertFalse((self.root/'input.txt').exists())
        for arm, nonce in [('B', NONCE), ('C2', NONCE.upper())]:
            with self.assertRaises(Invalid):
                worker.prepare(self.root, arm, f, BUILD, RECIPE, nonce)
        self.root.chmod(0o750)
        with self.assertRaises(Invalid):
            worker.prepare(self.root, 'R', f, BUILD, RECIPE, NONCE)

    def test_linked_or_writable_plan_and_duplicate_keys_are_not_a_freeze(self):
        path = self.put('plan.json', {'recipe': RECIPE})
        with self.assertRaises(Invalid):
            worker.receipt(path)
        path.chmod(0o400)
        other = self.root/'old.json'
        other.hardlink_to(path)
        with self.assertRaises(Invalid):
            worker.receipt(path)
        other.unlink()
        other.symlink_to(path)
        with self.assertRaises(OSError):
            worker.receipt(other)
        bad = self.put('duplicate.json', '{"arm":"S1","arm":"R"}')
        bad.chmod(0o400)
        with self.assertRaises(Invalid):
            worker.receipt(bad)

    def test_unrelated_or_reused_process_cannot_attest_an_arm(self):
        cfg = dict(exe='/worker', args=['--spec', '4'], extra_env={worker.ENV: str(self.root)})
        env = dict(cfg['extra_env'], STRATA_START_RETRIES='0', STRATA_NO_PRESET='1', STRATA_KEEP_LEFTOVERS='1',
                   CUDA_VISIBLE_DEVICES='0', CUDA_DEVICE_ORDER='PCI_BUS_ID')
        cmd = ['/worker', '--serve', '--spec', '4', '--conversation-cache-mib', '11264']
        effective = dict(cmd=cmd, env=env, pid=42, sha256=BUILD)
        owner = dict(invocation='first', unit='unit1', boot='same', group='/unit1', inode=1)
        prior = worker.launch(effective, owner, cfg, BUILD, self.root, [])
        for change in (dict(cmd=cmd + ['--parallel', '2']), dict(sha256=RECIPE),
                       dict(env=dict(env, STRATA_DETERMINISTIC='1')), dict(env=dict(env, STRATA_REPLAY31_DIR='/old'))):
            with self.assertRaises(Invalid):
                worker.launch(dict(effective, **change), owner, cfg, BUILD, self.root, [])
        fresh = dict(owner, invocation='next', unit='unit2', inode=2, group='/unit2')
        for pid, candidate in ((42, fresh), (43, owner), (43, dict(fresh, boot='new'))):
            with self.assertRaises(Invalid):
                worker.launch(dict(effective, pid=pid), candidate, cfg, BUILD, self.root, [prior])

    def test_missing_or_foreign_samples_and_paging_cannot_be_safe(self):
        mon = SimpleNamespace(peak=12000, minimum=1600, available=9 << 30, owner={'inode': 2},
                              paging=SimpleNamespace(peak=0), check=self._check)
        safety = dict(gpu_free_min_mib=1600, mem_available_min=9 << 30, peak_cgroup_bytes=12000,
                      paging_peak=0, error=None)
        sample = dict(pids=[42], cpu=[dict(pid=42)], cg=dict(inode=2))
        for samples in ([], [dict(pids=[])], [dict(sample, cg=dict(inode=3))],
                        [sample, dict(sample, pids=[41, 42])], [sample, dict(pids=[])]):
            with self.assertRaises(Invalid):
                worker.released(mon, safety, samples, 42)
        mon.paging.peak = 4096
        with self.assertRaises(Invalid):
            worker.released(mon, dict(safety, paging_peak=4096), [sample], 42)

    def _check(self):
        if getattr(self, 'interrupted', False):
            raise InterruptedError

    def test_native_failure_survives_sse_rejection_but_not_interruption(self):
        worker.prepare(self.root, 'R', self.fixture, BUILD, RECIPE, NONCE)
        self.put('capture.bin', 'framing is checked separately by the capture reader')
        self.put('difference.json', DELTA)
        requests = []

        def rejected(key, body):
            requests.append(body)
            raise Invalid('invalid stream event')

        mon = SimpleNamespace(chat=rejected, check=self._check)
        stream = worker.transport(mon, 'private', {'seed': 173})
        self.assertEqual(requests, [{'seed': 173}])
        self.assertEqual(worker.observations(self.root, 'R', stream), dict(difference=DELTA))
        for arm, response in (('C1', None), ('S1', None), ('R', {})):
            with self.assertRaises(Invalid):
                worker.observations(self.root, arm, response)
        self.put('completion.json', {'emitted': [1, 2], 'finish': 'stop'})
        with self.assertRaises(Invalid):
            worker.observations(self.root, 'R', stream)
        self.interrupted = True
        with self.assertRaises(InterruptedError):
            worker.transport(mon, 'private', {'seed': 173})

    def test_accept_native_length_only_with_exact_untouched_stream_counts(self):
        worker.prepare(self.root, 'C1', self.fixture, BUILD, RECIPE, NONCE)
        window = dict(position=20050, proposals=[7], input=digest('input'), selected=[7, 9], logits=digest('head'))
        completion = dict(emitted=[1, 7, 9] + [4] * 61, finish='length')
        self.put('completion.json', completion)
        self.put('suffix.sha256', digest('suffix'))
        self.put('window.json', window)
        usage = dict(prompt_tokens=20050, completion_tokens=64, total_tokens=20114)
        timings = dict(cache_n=0, prompt_n=20050, predicted_n=64)
        stream = dict(usage=usage, timings=timings, model='qwen4-strata-256k', finish='length')
        expected = dict(window, **completion, suffix=digest('suffix'))
        self.assertEqual(worker.observations(self.root, 'C1', stream), expected)
        for rejected in (None, dict(stream, finish='stop'), dict(stream, timings=dict(timings, predicted_n=63)),
                         dict(stream, timings=dict(timings, cache_n=20017, prompt_n=33))):
            with self.assertRaises(Invalid):
                worker.observations(self.root, 'C1', rejected)
        for bad in (dict(window, reduction=digest('extra')), dict(window, safe=True), dict(window, selected=[9, 7])):
            self.put('window.json', bad)
            with self.assertRaises(Invalid):
                worker.observations(self.root, 'C1', stream)
        self.put('window.json', window)
        self.put('suffix.sha256', digest('suffix') + '\n')
        with self.assertRaises(Invalid):
            worker.observations(self.root, 'C1', stream)


if __name__ == '__main__':
    unittest.main()
