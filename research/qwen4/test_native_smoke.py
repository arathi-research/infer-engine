import copy
from contextlib import contextmanager
import json
import mmap
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import native_headroom as pressure
import native_reserve as reserve
import run_native_smoke as smoke


def cases():
    a = dict(ids=[5, 6, 7, 8], text='The sum is 42', prompt_tokens=37)
    b = dict(ids=[9, 10], text='violet lantern', prompt_tokens=40)
    short = dict(ids=[5], text='The', prompt_tokens=37)
    expected = [a, b, copy.deepcopy(a), short]
    rows = [dict(copy.deepcopy(row), completion_tokens=len(row['ids']),
                 finish_reason='length' if i == 3 else 'stop', stop_id=None if i == 3 else 248046)
            for i, row in enumerate(expected)]
    return rows, expected


class QualityTest(unittest.TestCase):
    def test_exact_independent_and_repeat_completions(self):
        rows, expected = cases()
        smoke.validate_rows(rows, expected)
        for index, field, value in ((1, 'text', 'copper bell'), (1, 'ids', [5, 6]),
                                    (0, 'prompt_tokens', 40), (0, 'completion_tokens', True),
                                    (0, 'ids', [248046, 6, 7, 8]), (0, 'stop_id', None),
                                    (2, 'stop_id', 248044), (2, 'finish_reason', 'length'),
                                    (3, 'ids', [6]), (3, 'text', 'sum'), (3, 'stop_id', 248046),
                                    (3, 'finish_reason', 'context')):
            with self.subTest(index=index, field=field, value=value):
                changed = copy.deepcopy(rows)
                changed[index][field] = value
                with self.assertRaises(smoke.panel.Invalid):
                    smoke.validate_rows(changed, expected)
        with self.assertRaisesRegex(smoke.panel.Invalid, 'case count'):
            smoke.validate_rows(rows[:3], expected)

    def test_public_stock_requires_actual_correct_stop(self):
        response = dict(model='qwen4-256k', usage=dict(prompt_tokens=31, completion_tokens=2, total_tokens=33),
                        choices=[dict(message=dict(role='assistant', content='picker ready'), finish_reason='stop')])
        result = smoke._public_result(response, ('qwen4-256k',))
        self.assertEqual(result['completion_tokens'], 2)
        with self.assertRaisesRegex(RuntimeError, 'model'):
            smoke._public_result(response, ('different-model',))
        response['choices'][0]['message']['content'] = 'picker not ready'
        with self.assertRaisesRegex(RuntimeError, 'generation failed'):
            smoke._public_result(response, ('qwen4-256k',))


class PlanTest(unittest.TestCase):
    def test_wrong_digest_drift_expiry_and_rollback(self):
        plan = dict(boot='boot', at=200, argv=['--context', '262144'], inputs={'trunk': {'sha': '1'}},
                    predecessor={'invocation': 'stock'})
        sha = smoke.guard.digest(plan)
        now = 200 + smoke.guard.LIFETIME - smoke.guard.limit(smoke.TRACK)
        smoke.validate_plan(plan, copy.deepcopy(plan), sha, now)
        for key, value in (('boot', 'next-boot'), ('argv', ['--context', '4096']), ('inputs', {'trunk': {'sha': '2'}}),
                           ('predecessor', {'invocation': 'different'})):
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, 'drift'):
                smoke.validate_plan(plan, dict(plan, **{key: value}), sha, now)
        with self.assertRaisesRegex(RuntimeError, 'drift'):
            smoke.validate_plan(plan, plan, '0'*64, now)
        for invalid_now in (199, now + 1):
            with self.subTest(invalid_now=invalid_now), self.assertRaisesRegex(RuntimeError, 'stale'):
                smoke.validate_plan(plan, plan, sha, invalid_now)

    def test_freeze_can_resume_only_with_identical_sealed_requests(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(smoke.guard, 'owned'):
            run = Path(tmp)
            path = run/'requests.json'
            smoke._freeze_requests(run)
            old_inode = path.stat().st_ino
            smoke._freeze_requests(run)
            self.assertEqual(path.stat().st_ino, old_inode)
            self.assertEqual(json.loads(path.read_text()), smoke.requests())
            with patch.object(smoke, 'requests', return_value=[dict(prompt='changed', max_tokens=1)]):
                with self.assertRaisesRegex(RuntimeError, 'different native requests'):
                    smoke._freeze_requests(run)
            self.assertEqual(json.loads(path.read_text()), smoke.requests())

    def test_spent_witness_blocks_same_or_sibling_run_without_journal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root/'public-189-AAAAAAAA', root/'public-189-BBBBBBBB'
            first.mkdir()
            second.mkdir()
            # Filesystem ownership policy is tested by the existing guard suite.
            with patch.object(smoke.guard, 'private'):
                with smoke._registration(first, root, freeze=True):
                    smoke._durable(first/'plan.json', {'frozen': True})
                with smoke._registration(first, root, freeze=False):
                    smoke._durable(first/'attempt.json', {'started': True})
                for run, freeze in ((first, False), (first, True), (second, False), (second, True)):
                    with self.subTest(run=run.name, freeze=freeze), self.assertRaisesRegex(RuntimeError, 'attempted'):
                        with smoke._registration(run, root, freeze=freeze):
                            self.fail('spent run admitted')

    def test_paging_study_cannot_reopen_either_ticket(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(smoke.guard, 'private'):
            root = Path(tmp)
            old, new, extra = (root/name for name in
                               ('public-189-AAAAAAAA', 'public-191-BBBBBBBB', 'public-191-CCCCCCCC'))
            for folder in (old, new, extra):
                folder.mkdir()
            smoke._durable(old/'attempt.json', {'spent': True})
            with smoke._registration(new, root, freeze=True, issue=191):
                smoke._durable(new/'plan.json', {'frozen': True})
            with smoke._registration(new, root, freeze=False, issue=191):
                smoke._durable(new/'attempt.json', {'spent': True})
            for folder, issue in ((new, 191), (extra, 191), (old, 189), (extra, 193)):
                with self.subTest(issue=issue), self.assertRaises(RuntimeError):
                    with smoke._registration(folder, root, freeze=True, issue=issue):
                        self.fail('unexpected native ticket')

    def test_pressure_requires_both_predecessors_and_does_not_reopen_them(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(smoke.guard, 'private'):
            root = Path(tmp)
            original, paging, current = [root/f'public-{n}-AAAAAAAA' for n in (189, 191, 195)]
            with self.assertRaisesRegex(RuntimeError, 'both prior'):
                smoke._study(None, paging)
            for path in (original, paging, current):
                path.mkdir()
            for old in (original, paging):
                smoke._durable(old/'attempt.json', {'spent': True})
            with smoke._registration(current, root, freeze=True, issue=smoke._study(original, paging)):
                smoke._durable(current/'plan.json', {'frozen': True})
            with smoke._registration(current, root, freeze=False, issue=195):
                smoke._durable(current/'attempt.json', {'spent': True})
            for path, issue in ((original, 189), (paging, 191), (current, 195), (root/'public-195-BBBBBBBB', 195)):
                with self.subTest(issue=issue), self.assertRaisesRegex(RuntimeError, 'attempted'):
                    with smoke._registration(path, root, freeze=False, issue=issue):
                        self.fail('spent native ticket')

    def test_repeat_requires_same_inputs_and_restored_generation(self):
        def recipe(run):
            return dict(run=run, predecessor='restored', router='new-router', boot='same',
                        cfg={'model': 'qwen4'}, binary='stock', binary_sha256='native', tokens={'ids': [1]},
                        argv=['--context', '262144', '--requests-file', run+'/requests.json'],
                        inputs={run+'/infer-engine': {'sha': 'native'}, run+'/requests.json': {'sha': 'requests'},
                                '/weights': {'sha': 'trunk'}})
        old, new = recipe('/previous'), recipe('/current')
        returned = dict(owner='restored', router='new-router')
        smoke._match_previous(new, old, returned)
        for key, value in (('predecessor', 'replacement'), ('router', 'replacement'), ('boot', 'rebooted'),
                           ('binary_sha256', 'other'), ('tokens', {'ids': [2]}),
                           ('argv', ['--context', '128', '--requests-file', '/current/requests.json']),
                           ('argv', old['argv'])):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                smoke._match_previous(dict(new, **{key: value}), old, returned)
        for path in new['inputs']:
            candidate = copy.deepcopy(new)
            candidate['inputs'][path]['sha'] = 'changed'
            with self.subTest(path=path), self.assertRaisesRegex(RuntimeError, 'workload'):
                smoke._match_previous(candidate, old, returned)

    def test_ledger_charges_poller_time_and_binds_the_exact_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            at, sha = 200, 'a'*64
            attempt = dict(at=at, plan=sha, boot='boot', track=smoke.TRACK, issue=189, seconds=420)
            plan = dict(at=at - 1, boot='boot')
            with patch.object(smoke.guard, 'clock', return_value=at + 19):
                ledger = smoke.SmokeLedger(root, attempt, plan)
                with self.assertRaisesRegex(RuntimeError, 'scope'):
                    ledger.reserve(188, smoke.TRACK, sha)
                with self.assertRaisesRegex(RuntimeError, 'scope'):
                    ledger.reserve(189, smoke.TRACK, 'b'*64)
                start = ledger.reserve(189, smoke.TRACK, sha)
            with patch.object(smoke.guard, 'clock', return_value=at + 191):
                end = ledger.finish(True, 'rejected')
            self.assertEqual(start['at'], at)
            self.assertEqual(start['prev'], smoke.guard.digest(attempt))
            self.assertEqual(start['seconds'] - smoke.guard.RESERVE, 240)
            self.assertEqual(end['elapsed'], 191)
            self.assertEqual(json.loads((root/(smoke.TRACK+'.json')).read_text()), start)


class HeadroomTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(host=dict(free=2 << 30, available=18 << 30, pswpin=1, pswpout=2,
                                  pgscan_direct=3, pgscan_kswapd=4, oom_kill=0),
                        mapped=[100, 200], inactive=4 << 30, file=6 << 30, mapped_file=2 << 30,
                        dirty=0, shmem=0, writes=2)

    def test_worker_mmap_is_in_use_even_after_original_descriptor_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'dense.bin'
            path.write_bytes(b'a'*4096)
            ids = {(path.stat().st_dev, path.stat().st_ino)}
            self.assertTrue(pressure._unused(os.getpid(), ids))
            with path.open('rb') as stream:
                self.assertFalse(pressure._unused(os.getpid(), ids))
                mapping = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
            with mapping, patch.object(Path, 'iterdir', return_value=iter(())):
                self.assertFalse(pressure._unused(os.getpid(), ids))
            self.assertTrue(pressure._unused(os.getpid(), ids))

    def test_replaced_loader_and_weight_paths_cannot_receive_cache_advice(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'dense.bin'
            path.write_bytes(b'original')
            stamp = smoke._stamp(path)
            with path.open('rb') as stream:
                self.assertEqual(pressure._check_file(path, stream.fileno(), stamp), tuple(stamp[1:3]))
                replacement = path.with_suffix('.tmp')
                replacement.write_bytes(b'replaced')
                replacement.replace(path)
                with self.assertRaisesRegex(RuntimeError, 'identity'):
                    pressure._check_file(path, stream.fileno(), stamp)
            weights = path.with_suffix('.gguf')
            path.rename(weights)
            with weights.open('rb') as stream, self.assertRaisesRegex(RuntimeError, 'identity'):
                pressure._check_file(weights, stream.fileno(), smoke._stamp(weights))

    def test_one_model_mapping_loss_cannot_hide_behind_another_growing(self):
        pressure._progress(self.row, dict(self.row, mapped=[100, 210]))
        with self.assertRaisesRegex(RuntimeError, 'residency'):
            pressure._progress(self.row, dict(self.row, mapped=[99, 210]))
        with self.assertRaisesRegex(RuntimeError, 'pressure'):
            pressure._progress(self.row, dict(self.row, writes=3))

    def test_single_swap_read_or_concurrent_reclaim_invalidates_quiet_start_and_late_return(self):
        start = self.row['host']
        pressure.check_quiet(start, dict(start))
        with self.assertRaisesRegex(RuntimeError, 'physical'):
            pressure.check_quiet(start, dict(start, free=(2 << 30)-1))
        for key in ('pswpin', 'pswpout', 'pgscan_direct', 'pgscan_kswapd', 'oom_kill'):
            changed = dict(start, **{key: start[key]+1})
            with self.subTest(key=key), patch.object(pressure, '_host', return_value=changed):
                with self.assertRaisesRegex(RuntimeError, 'during admission'):
                    pressure.check_quiet(start, changed)
                self.assertFalse(pressure.final_check(start)['clean'])


class ReserveTest(unittest.TestCase):
    def test_only_a_whole_cached_interior_away_from_live_or_special_pages(self):
        pages = 8192
        status = bytearray(pages)
        cache = bytearray([1])*pages
        status[1024] = 0x80  # present
        status[3072] = 0x40  # swapped
        status[4096] = 0x04  # guard
        cache[6272] = 0
        lo, count = reserve._extent(status, cache, pages*4096-1, 0)
        self.assertEqual((lo, count), (5120, 1024))
        self.assertEqual(status[lo:lo+count], bytes(count))
        self.assertEqual(cache[lo:lo+count], b'\x01'*count)
        self.assertIsNone(reserve._extent(status, bytes(pages), pages*4096, 0))
        self.assertIsNone(reserve._extent(status, cache, pages*4096, 4 << 30))
        with self.assertRaisesRegex(RuntimeError, 'incomplete'):
            reserve._extent(status, cache[:-1], pages*4096, 0)

    def test_extent_budget_and_retention_are_per_page_not_just_counts(self):
        pages = 1 << 20
        cached, status = b'\x01'*pages, bytes(pages)
        self.assertEqual(reserve._extent(status, cached, pages*4096, 0), (512, 524288))
        self.assertEqual(reserve._extent(status, cached, pages*4096, 3 << 30), (512, 131072))
        self.assertEqual(reserve._retained(b'\x81\x00', b'\xa1\x00')['pages'], 1)
        with self.assertRaisesRegex(RuntimeError, 'page set'):
            reserve._retained(b'\x81\x00', b'\x00\x81')
        with self.assertRaisesRegex(RuntimeError, 'page set'):
            reserve._retained(b'\x81\x00', b'\x81')

    def test_predecessor_cannot_be_substituted_or_spent(self):
        with self.assertRaisesRegex(RuntimeError, 'incomplete native history'):
            smoke._study(Path('first'), None, Path('third'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {'before': {}, 'after': {}}
            first = dict(repeat={'scope': ['terminal']})
            previous = dict(repeat=dict(parent=smoke.PAGING_PLAN, scope=['terminal'],
                                        preparation=smoke.guard.digest(data)))
            with (patch.object(smoke, '_prior', return_value=previous),
                  patch.object(smoke, '_match_previous'), patch.object(smoke, '_sealed', return_value=data)):
                for name in ('attempt.json', 'native-cli.jsonl', 'comparison', 'recovery'):
                    path = root/name
                    path.touch()
                    with self.subTest(name=name), self.assertRaisesRegex(RuntimeError, 'unattempted'):
                        smoke._reserve_parent(None, root, first, {})
                    path.unlink()

    def test_failed_reserve_is_recorded_before_any_interruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            plan = dict(issue=197, inputs={})
            before = dict(free=2 << 30, available=32 << 30)
            failed = dict(start=before, end=dict(before, free=(2 << 30)-1))
            modules = {'deep256_campaign_window': SimpleNamespace(Window=None, operator=lambda: None),
                       'deep256_isolation': SimpleNamespace()}
            with (patch.dict(sys.modules, modules), patch.object(pressure, 'quiet', return_value=failed),
                  self.assertRaisesRegex(RuntimeError, 'physical headroom')):
                smoke._execute(None, run, plan)
            self.assertEqual(json.loads((run/'admission.json').read_text()), failed)
            self.assertFalse((run/'attempt.json').exists())
            self.assertFalse((run/'recovery').exists())


class RecoveryTest(unittest.TestCase):
    def test_pre_stop_failure_needs_no_restart_but_changed_owners_need_witnesses(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(smoke.guard, 'owned'):
            work = Path(tmp)
            stock, router = {'invocation': 'stock', 'boot': 'boot'}, {'invocation': 'router'}
            plan = dict(predecessor=stock, router=router, boot=stock['boot'])
            window = SimpleNamespace(work=work, plan=plan, pending_unit=None, restored=False)
            smoke._durable(work/'router-before.json', router)
            smoke._verify_window_return(window, stock, router)
            with self.assertRaisesRegex(RuntimeError, 'unverified native stock return'):
                smoke._verify_window_return(window, dict(stock, invocation='unverified'), router)
            smoke._durable(work/'router-closed.json', {})
            with self.assertRaisesRegex(RuntimeError, 'unverified picker return'):
                smoke._verify_window_return(window, stock, router)
            with self.assertRaisesRegex(RuntimeError, 'unverified picker return'):
                smoke._verify_window_return(window, stock, dict(invocation='unverified'))
            smoke._durable(work/'restored.json', stock)
            with self.assertRaisesRegex(RuntimeError, 'unverified native stock return'):
                smoke._verify_window_return(window, stock, router)

    def test_terminal_evidence_and_public_recovery_fail_independently(self):
        class Window:
            def __init__(self, run, plan, ledger):
                self.work = run/'comparison'

            def execute(self, compare):
                raise smoke.panel.Invalid('host paging')

        @contextmanager
        def suspend(*args, **kwargs):
            yield

        modules = {'deep256_campaign_window': SimpleNamespace(Window=Window, operator=lambda: None),
                   'deep256_isolation': SimpleNamespace(suspend=suspend)}
        host = SimpleNamespace(save=smoke._durable, cancelled=None)
        before, after = dict(oom=0, pswpin=1), dict(oom=0, pswpin=3)
        plan = dict(issue=191, boot='boot', at=200, inputs={}, repeat={'scope': ['terminal']})
        for closing, error in ((after, 'busy public slot'), (RuntimeError('lost scope'), 'lost scope')):
            with (self.subTest(error=error), tempfile.TemporaryDirectory() as tmp,
                  patch.dict(sys.modules, modules), patch.object(smoke.guard, 'clock', return_value=201),
                  patch.object(smoke, '_scope_sample', side_effect=[before, closing]),
                  patch.object(smoke, '_recover', side_effect=RuntimeError(error) if closing is after else None) as recover):
                run = Path(tmp)
                with self.assertRaisesRegex(RuntimeError, error):
                    smoke._execute(host, run, plan)
                recover.assert_called_once()
                self.assertFalse((run/'decision.json').exists())
                if closing is after:
                    self.assertEqual(json.loads((run/'recovery/terminal.json').read_text()), after)
                    self.assertEqual(json.loads((run/'attempt.json').read_text())['terminal'], before)

    def test_quality_rejection_restores_pollers_and_does_not_issue_success(self):
        rows, expected = cases()
        rows[1]['text'] = 'wrong item'
        events = []

        @contextmanager
        def suspend(*args, **kwargs):
            events.append('paused')
            yield
            events.append('resumed')

        def recover(*args):
            events.append('verified stock')

        class Window:
            def __init__(self, run, plan, ledger):
                self.work, self.plan = run/'comparison', plan

            def execute(self, compare):
                try:
                    return compare(self)
                finally:
                    events.append('window drained')

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            plan = dict(issue=189, boot='boot', at=200, inputs={}, native_binary=str(run/'infer-engine'), router={'identity': 'router'},
                        argv=['--guarded'], binary_sha256='0'*64, tokens={'expected': expected})
            host = SimpleNamespace(_router_closed=lambda: None, cancelled=None,
                                   save=lambda *_: events.append('private rows'))
            modules = {'deep256_campaign_window': SimpleNamespace(Window=Window, operator=lambda: None),
                       'deep256_isolation': SimpleNamespace(suspend=suspend, paused=lambda _: None)}
            with (patch.dict(sys.modules, modules), patch.object(smoke, '_recover', side_effect=recover),
                  patch.object(smoke, '_sealed', return_value=plan['router']),
                  patch.object(smoke.guard, 'clock', return_value=201),
                  patch.object(smoke.native_worker, 'run_worker', return_value=rows) as worker,
                  self.assertRaisesRegex(smoke.panel.Invalid, 'exact answer mismatch')):
                smoke._execute(host, run, plan)
            self.assertEqual(events, ['paused', 'private rows', 'window drained', 'resumed', 'verified stock'])
            self.assertEqual(worker.call_count, 1)
            self.assertTrue((run/'attempt.json').is_file())
            self.assertFalse((run/'decision.json').exists())


if __name__ == '__main__':
    unittest.main()
