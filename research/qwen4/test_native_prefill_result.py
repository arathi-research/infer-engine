"""CPU-only controller and replay fixtures; no real client, worker, or grader."""
from contextlib import contextmanager, nullcontext
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import deep256_isolation as isolation
import deep256_panel as panel
import native_inputs
import native_prefill_result as result
import run_native_parity as parity
import run_native_prefill as controller
import run_native_smoke as smoke


ticket = controller.ticket
_GRADE = dict(checks=2, primary=True, holdout=True, verified=True)
_MISMATCH = dict(left='A1', right='B1', request=0, position=5, field='picks')


class PrefillController(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name).resolve()
        self.root = self.data/'qwen4-trial/optimization'
        self.root.mkdir(parents=True)
        self.run = self.root/'public-203-AAAAAAAA'
        self.run.mkdir(mode=0o700)
        self.work = self.run/'comparison'
        self.plan = dict(at=100, boot='boot', issue=ticket.ISSUE, track=ticket.TRACK, seconds=ticket.CAP,
                         recovery=guard.RESERVE, minimum_s=ticket.MINIMUM, arm_s=ticket.ARM_SECONDS,
                         run=str(self.run), scope=[], cfg={}, predecessor={'invocation': 'stock'},
                         router={'invocation': 'picker'}, inputs={}, argv=['--guarded'], diagnostic={},
                         revision='revision', parent='parent', binary_sha256='1'*64, program='test-program')
        self.bind()
        self.proof = dict(restored=True, ledger='completed',
                          host=dict(clean=True, observer_warning=False, terminal_swap_in=0))
        self.launches = []
        self.h = SimpleNamespace(_router_closed=lambda: None, cancelled=Event())
        self.attempt = dict(at=110, admission={'start': {}, 'end': {}}, terminal={'oom': 0})

    def bind(self):
        self.plan['bindings'] = ticket._arm_bindings(self.plan)

    def window(self):
        self.work.mkdir(mode=0o700)
        smoke._durable(self.work/'router-before.json', self.plan['router'])
        return SimpleNamespace(run=self.run, plan=self.plan, work=self.work, pending_unit=None,
                               budget=lambda *args: None)

    def worker(self, win, binary, argv, digest, count, *, arm):
        self.assertEqual((binary, argv, digest), ticket.command(self.run, self.plan, arm))
        self.assertEqual(count, 5)
        self.launches.append(arm)
        folder = win.work/arm
        folder.mkdir(mode=0o700)
        for name, mode in result.parity._PROOF.items():
            target = folder/name
            target.write_bytes(b'proof\n')
            target.chmod(mode)
        for name in ('output.jsonl', 'study.jsonl', 'study.jsonl.logits'):
            path = folder/name
            with path.open('wb') as stream:
                if name.endswith('.logits'):
                    stream.truncate(5 * 248320 * 4)
                else:
                    stream.write(arm.encode())
            path.chmod(0o600)

    def verify_worker(self, folder, binary, argv, digest, boot, *, track):
        self.assertEqual(track, ticket.TRACK)
        arm = folder.name
        self.assertEqual((binary, argv, digest, boot), (*ticket.command(self.run, self.plan, arm), 'boot'))
        first = 120 + 10*native_inputs.ORDER.index(arm)
        return dict(invocation=arm, unit=arm, first=first, last=first+4, bytes=2)

    def oracle(self, diagnostic, bundles, bindings, reference, *, grade):
        if grade and not (self.run/'handback.json').is_file():
            self.fail('grading without sealed handback')
        return dict(difference=None, metrics={'arms': len(bundles)}, coding=_GRADE if grade else None,
                    timing=False, deployment=False)

    def capture(self, check):
        win = self.window()
        records = []
        with (patch.object(isolation, 'paused'), patch.object(parity.native_worker, 'run_worker', self.worker),
              patch.object(result.parity.native_arm_proof, 'verify', self.verify_worker),
              patch.object(controller.native_study, 'check', check)):
            difference = controller._panel(self.h, win, None, None, records)
        capture = dict(records=records, difference=difference)
        smoke._durable(self.work/'panel.json', capture)
        return capture

    def test_busy_refusal_leaves_ticket_spent_without_public_request(self):
        for name in ('infer-engine', 'plan.json', 'requests.json'):
            (self.run/name).touch()
        win = SimpleNamespace(run=self.run, plan=self.plan)
        window = SimpleNamespace(Window=lambda *args: win, operator=lambda: None)
        with (patch.dict(sys.modules, {'deep256_campaign_window': window}),
              patch.object(guard, 'clock', return_value=110), patch.object(parity.native_headroom, 'check_quiet'),
              patch.object(parity.native_headroom, 'quiet', return_value=self.attempt['admission']),
              patch.object(parity.native_headroom, 'final_check', return_value={'clean': True}),
              patch.object(smoke, '_scope_sample', return_value={'oom': 0}),
              patch.object(isolation, 'suspend', side_effect=RuntimeError('busy public slot')),
              patch.object(smoke, '_recover', side_effect=AssertionError('unexpected public request'))):
            with ticket.registration(self.run, self.root, freeze=False), self.assertRaisesRegex(RuntimeError, 'busy'):
                controller.execute(self.h, self.run, self.plan, None, None)
            with self.assertRaisesRegex(RuntimeError, 'spent'), ticket.registration(self.run, self.root, freeze=False):
                self.fail('reopened a refused ticket')
        self.assertFalse((self.run/'diagnostic.json').exists())

    def test_drift_between_prefix_and_next_launch_stops_before_b1(self):
        source = self.run/'infer-engine'
        source.write_bytes(b'frozen')
        self.plan['inputs'][str(source)] = {'stamp': smoke._stamp(source)}
        self.bind()

        def changed(*args, **kwargs):
            source.write_bytes(b'changed source')
            return self.oracle(*args, **kwargs)

        with self.assertRaisesRegex(RuntimeError, 'inputs changed'):
            self.capture(changed)
        self.assertEqual(self.launches, ['A1'])
        self.assertFalse((self.work/'panel.json').exists())

    def test_mismatch_stops_at_b1_and_short_equal_capture_is_not_a_verdict(self):
        def differs(diagnostic, bundles, bindings, reference, *, grade):
            self.assertFalse(grade)
            observed = self.oracle(diagnostic, bundles, bindings, reference, grade=grade)
            if 'B1' in bundles:
                observed['difference'] = _MISMATCH
            return observed

        captured = self.capture(differs)
        self.assertEqual(self.launches, ['A1', 'B1'])
        with (patch.object(result.parity.native_arm_proof, 'verify', self.verify_worker),
              patch.object(result.native_study, 'check', differs)):
            report = result.finalize(self.run, self.plan, captured, dict(self.proof, ledger='rejected'), None)
            self.assertEqual((report['outcome'], report['difference'], report['coding']), ('mismatch', _MISMATCH, None))
            with self.assertRaisesRegex(RuntimeError, 'incomplete study comparison'):
                result.finalize(self.run, self.plan, dict(captured, difference=None), self.proof, None)

    def test_standalone_replay_refuses_wrong_seal_without_host_or_inherited_modules(self):
        smoke._durable(self.run/'diagnostic.json', {})
        result = subprocess.run(
            [sys.executable, '-B', controller.__file__, 'replay', '--run', str(self.run),
             '--decision-sha256', '0'*64], cwd=self.data, env={'INFER_DATA_DIR': str(self.data)},
            capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, b'')
        self.assertIn(b'unrecognized study decision seal', result.stderr)

    def test_replay_preserves_grade_without_grading_or_accepting_stale_seals(self):
        captured = self.capture(self.oracle)
        for path, data in [('plan.json', self.plan), ('attempt.json', self.attempt), ('handback.json', self.proof)]:
            smoke._durable(self.run/path, data)
        with (patch.dict(os.environ, {'INFER_DATA_DIR': str(self.data)}),
              patch.object(result.parity.native_arm_proof, 'verify', self.verify_worker),
              patch.object(result.parity, 'handback', return_value=self.proof),
              patch.object(ticket, 'reference', return_value=None),
              patch.object(result.native_study, 'check', side_effect=self.oracle) as check):
            decision = result.finalize(self.run, self.plan, captured, self.proof, None)
            self.assertTrue(check.call_args.kwargs['grade'])
            self.assertEqual(decision['outcome'], 'equal')
            smoke._durable(self.run/'diagnostic.json', decision)
            digest = hashlib.sha256((self.run/'diagnostic.json').read_bytes()).hexdigest()
            self.assertEqual(result.replay(self.run, digest), decision)
            self.assertFalse(check.call_args.kwargs['grade'])
            with self.assertRaisesRegex(RuntimeError, 'decision seal'):
                result.replay(self.run, '0'*64)
            check.side_effect = lambda *a, **kw: dict(self.oracle(*a, **kw), metrics={'arms': 3})
            with self.assertRaisesRegex(RuntimeError, 'replay mismatch'):
                result.replay(self.run, digest)
            check.side_effect = self.oracle
            path = self.work/'A2'/'study.jsonl'
            path.chmod(0o600)
            path.write_bytes(b'B1')
            path.chmod(0o400)
            with self.assertRaisesRegex(ValueError, 'capture seal mismatch'):
                result.replay(self.run, digest)

    def test_nonfatal_return_review_records_metrics_without_scoring(self):
        captured = self.capture(self.oracle)
        with (patch.object(result.parity.native_arm_proof, 'verify', self.verify_worker),
              patch.object(result.native_study, 'check', side_effect=self.oracle) as check):
            for change in (dict(clean=False), dict(observer_warning=True), dict(terminal_swap_in=1)):
                with self.subTest(change=change):
                    proof = dict(self.proof, host=dict(self.proof['host'], **change))
                    if change.get('observer_warning'):
                        proof['ledger'] = 'rejected'
                    report = result.finalize(self.run, self.plan, captured, proof, None)
                    self.assertFalse(check.call_args.kwargs['grade'])
                    self.assertEqual(report['outcome'], 'return_review')
                    self.assertEqual(report['metrics'], {'arms': 4})
                    self.assertTrue(report['restored'])
                    self.assertIsNone(report['coding'])
                    self.assertFalse(report['timing'])

    def test_bad_post_drain_capture_cannot_mask_failed_recovery(self):
        win = self.window()
        win.execute = lambda compare: compare(win)
        with (patch.object(isolation, 'suspend', return_value=nullcontext()), patch.object(isolation, 'paused'),
              patch.object(parity.native_worker, 'run_worker'),
              patch.object(smoke, '_scope_sample', return_value={'oom': 0}),
              patch.object(smoke, '_recover', side_effect=RuntimeError('unverified public return')),
              patch.object(parity.native_headroom, 'final_check', return_value={'clean': True}),
              self.assertRaisesRegex(RuntimeError, 'unverified public return')):
            parity._isolated(self.h, win, None, None, None, self.attempt,
                             protocol=ticket, capture_panel=controller._panel)
        self.assertFalse((self.work/'panel.json').exists())

    def test_return_only_collector_receipt_verifies_stock_but_cannot_grade(self):
        recovery = self.run/'recovery'
        before, after = [{name: dict(invocation=key) for name in isolation.POLLERS} for key in ('old', 'new')]

        @contextmanager
        def lost(*args, track):
            self.assertEqual(track, ticket.TRACK)
            yield
            smoke._durable(recovery/'pollers-return.json', dict(before=before, after=after, resumed=115))
            raise RuntimeError('lost isolation')

        def fail(_):
            raise panel.Invalid('invalid native capture after drain')

        owner, router = self.plan['predecessor'], self.plan['router']
        response = dict(model='qwen4-256k', usage=dict(prompt_tokens=35, completion_tokens=3, total_tokens=38),
                        choices=[dict(message=dict(role='assistant', content=smoke.PUBLIC_ANSWER), finish_reason='stop')])
        h = SimpleNamespace(guard=SimpleNamespace(locks=nullcontext), admit=lambda **kw: ({}, owner),
                            attest=lambda *args, **kw: None, _router_owner=lambda: router, live_key=lambda: 'fixture',
                            save=smoke._durable, request=lambda *args, **kw: response, ALIAS='qwen4-256k', MODEL='stock')
        win = self.window()
        win.execute = fail
        win.lane = SimpleNamespace(check=lambda **kw: None)
        with (patch.object(isolation, 'suspend', lost), patch.object(isolation, '_running', return_value=after),
              patch.object(guard, 'clock', return_value=120), patch.object(smoke, '_scope_sample', return_value={'oom': 0}),
              patch.object(parity.native_headroom, 'final_check', return_value={'clean': True}),
              self.assertRaisesRegex(RuntimeError, 'lost isolation')):
            parity._isolated(h, win, lambda: None, None, None, self.attempt, protocol=ticket)
        public = smoke._sealed(recovery/'verified.json')
        self.assertEqual(public['public']['answer_sha256'], guard.digest(smoke.PUBLIC_ANSWER))
        self.assertFalse((recovery/'pollers.json').exists())
        self.assertFalse((self.run/'diagnostic.json').exists())


if __name__ == '__main__':
    unittest.main()
