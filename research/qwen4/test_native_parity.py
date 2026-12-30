"""Adversarial ticket and handback fixtures. No serving or GPU access."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_guard as guard
import deep256_isolation as isolation
import deep256_panel as panel
import native_parity_plan as ticket
import native_parity_result as result
import run_native_parity as controller
import run_native_smoke as smoke
from test_native_comparison import _bundles, _flip, _plan, _Renderer, _seals, residency


class Ticket(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.run = self.root/'public-201-AAAAAAAA'
        self.run.mkdir(mode=0o700)
        self.plan = dict(at=100, boot='boot', issue=201, track=ticket.TRACK, seconds=1080,
                         recovery=180, minimum_s=ticket.MINIMUM, arm_s=200, argv=['--context', '262144'])
        self.digest = guard.digest(self.plan)
        self.attempt = dict(at=110, boot='boot', issue=201, track=ticket.TRACK, seconds=1080, plan=self.digest)

    def test_refusal_and_sibling_cannot_reopen_spent_registration(self):
        with patch.object(guard, 'private'):
            for name in ('archive.json', 'preflight.json', *ticket.IMAGES.values()):
                (self.run/name).touch()
            with ticket.registration(self.run, self.root, freeze=True):
                smoke._durable(self.run/'plan.json', self.plan)
                (self.run/'requests.json').touch()
            with ticket.registration(self.run, self.root, freeze=False):
                smoke._durable(self.run/'admission.json', {'failed': True})
            with self.assertRaisesRegex(RuntimeError, 'spent'), ticket.registration(self.run, self.root, freeze=False):
                self.fail('accepted failed admission')
            other = self.root/'public-201-BBBBBBBB'
            other.mkdir()
            with self.assertRaisesRegex(RuntimeError, 'conflicting'), ticket.registration(other, self.root, freeze=True):
                self.fail('accepted second directory')

    def test_cancellation_inside_quiet_interval_does_not_buy_a_second_observation(self):
        for name in ('archive.json', 'preflight.json', *ticket.IMAGES.values(), 'plan.json', 'requests.json'):
            (self.run/name).touch()
        module = SimpleNamespace(Window=None, operator=lambda: None)
        with (patch.dict(sys.modules, {'deep256_campaign_window': module}), patch.object(guard, 'private'),
              patch.object(controller.native_headroom, 'quiet', side_effect=KeyboardInterrupt)):
            with self.assertRaises(KeyboardInterrupt), ticket.registration(self.run, self.root, freeze=False):
                controller.execute(None, self.run, dict(self.plan, inputs={}), None, None)
            self.assertFalse((self.run/'attempt.json').exists())
            with self.assertRaisesRegex(RuntimeError, 'spent'), ticket.registration(self.run, self.root, freeze=False):
                self.fail('reopened interrupted admission')

    def test_cannot_reprice_borrow_or_make_a_late_start(self):
        for change in (dict(issue=197), dict(track=guard.NATIVE_CLI), dict(seconds=420), dict(recovery=0),
                       dict(arm_s=145), dict(minimum_s=185)):
            altered = dict(self.plan, **change)
            with self.subTest(change=change), self.assertRaises(RuntimeError):
                ticket.validate(altered, guard.digest(altered), 105)
        for at in (99, 100+guard.LIFETIME-1079):
            with self.assertRaisesRegex(RuntimeError, 'rollback'):
                ticket.validate(self.plan, self.digest, at)
        with patch.object(guard, 'clock', return_value=110 + 1080 - 180 - ticket.MINIMUM):
            ledger = ticket.Ledger(self.run, self.attempt, self.plan)
            with self.assertRaisesRegex(RuntimeError, 'late'):
                ledger.reserve(201, ticket.TRACK, self.digest)
            self.assertFalse(ledger.path.exists())

    def test_charge_includes_collectors_and_durable_witness_survives_journal_loss(self):
        with patch.object(guard, 'clock', return_value=120):
            ledger = ticket.Ledger(self.run, self.attempt, self.plan)
            with self.assertRaises(RuntimeError):
                ledger.reserve(197, guard.NATIVE_CLI, self.digest)
            reservation = ledger.reserve(201, ticket.TRACK, self.digest)
            ledger.finish(True, 'rejected')
            self.assertEqual(ledger.used, 10)
            self.assertGreater(isolation._fallback(ticket.TRACK)*60, reservation['seconds'])
            ledger.path.unlink()
            other = ticket.Ledger(self.run, self.attempt, self.plan)
            with self.assertRaises(FileExistsError):
                other.reserve(201, ticket.TRACK, self.digest)
            self.assertEqual(json.loads(ledger.path.with_suffix('.json').read_text()), reservation)

    def test_busy_before_suspension_preserves_refusal_and_never_chats(self):
        attempt = dict(self.attempt, terminal={'oom': 0}, admission={'end': {}})
        win = SimpleNamespace(run=self.run, plan=dict(scope=[]))
        with (patch.object(isolation, 'suspend', side_effect=RuntimeError('busy public slot')),
              patch.object(smoke, '_scope_sample', return_value={'oom': 0}),
              patch.object(smoke, '_recover', side_effect=AssertionError('unexpected public chat')),
              patch.object(controller.native_headroom, 'final_check', return_value={'clean': True}),
              self.assertRaisesRegex(RuntimeError, 'busy public slot')):
            controller._isolated(None, win, None, None, None, attempt)
        self.assertTrue(json.loads((self.run/'recovery/host-final.json').read_text())['clean'])

    def test_failed_scraper_coverage_verifies_public_return_but_cannot_grade(self):
        before, after = [{name: dict(invocation=key) for name in isolation.POLLERS} for key in ('old', 'new')]
        recovery = self.run/'recovery'

        @contextmanager
        def lost(*args, **kwargs):
            yield
            smoke._durable(recovery/'pollers-return.json', dict(before=before, after=after, resumed=200))
            raise RuntimeError('lost isolation')

        owner, router = {'invocation': 'stock'}, {'invocation': 'picker'}
        response = dict(model='qwen4-256k', usage=dict(prompt_tokens=35, completion_tokens=3, total_tokens=38),
                        choices=[dict(message=dict(role='assistant', content=smoke.PUBLIC_ANSWER), finish_reason='stop')])
        h = SimpleNamespace(guard=SimpleNamespace(locks=nullcontext), admit=lambda **kw: ({}, owner),
                            attest=lambda *a, **k: None, _router_owner=lambda: router, live_key=lambda: 'fixture',
                            save=smoke._durable, request=lambda *a, **kw: response, ALIAS='qwen4-256k', MODEL='stock')
        plan = dict(self.plan, scope=[], cfg={}, predecessor=owner, router=router)
        win = SimpleNamespace(run=self.run, plan=plan, work=self.run/'comparison', pending_unit=None,
                              lane=SimpleNamespace(check=lambda **kw: None), execute=lambda fn: None)
        attempt = dict(self.attempt, terminal={'oom': 0}, admission={'end': {}})
        with (patch.object(isolation, 'suspend', lost), patch.object(isolation, '_running', return_value=after),
              patch.object(guard, 'clock', return_value=201), patch.object(guard, 'owned'),
              patch.object(smoke, '_scope_sample', return_value={'oom': 0}),
              patch.object(controller.native_headroom, 'final_check', return_value={'clean': True}),
              self.assertRaisesRegex(RuntimeError, 'lost isolation')):
            controller._isolated(h, win, lambda: None, None, None, attempt)
        proof = json.loads((recovery/'verified.json').read_text())
        self.assertEqual(proof['public']['answer_sha256'], guard.digest(smoke.PUBLIC_ANSWER))
        self.assertFalse((recovery/'pollers.json').exists())
        self.assertFalse((self.run/'diagnostic.json').exists())

    def test_failure_after_suspension_recovers_before_raising_even_on_cancellation(self):
        events = []

        @contextmanager
        def suspend(*args, **kwargs):
            events.append('suspend')
            yield
            events.append('resume')

        def fail(compare):
            events.append('stop')
            raise KeyboardInterrupt

        def recover(*args):
            events.append('public')
            self.assertEqual(args[-1], 1190)

        attempt = dict(self.attempt, terminal={'oom': 0}, admission={'end': {}})
        win = SimpleNamespace(run=self.run, plan={'scope': []}, execute=fail)
        with (patch.object(isolation, 'suspend', suspend), patch.object(smoke, '_recover', recover),
              patch.object(smoke, '_scope_sample', return_value={'oom': 0}),
              patch.object(controller.native_headroom, 'final_check', return_value={'clean': False}),
              self.assertRaises(KeyboardInterrupt)):
            controller._isolated(None, win, None, None, None, attempt)
        self.assertEqual(events, ['suspend', 'stop', 'resume', 'public'])
        self.assertEqual(json.loads((self.run/'recovery/host-final.json').read_text()), {'clean': False})


class FirstDifference(unittest.TestCase):
    def test_missing_trace_after_verified_drain_is_not_a_host_incident(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            win = SimpleNamespace(run=run, work=run, plan=dict(router={}, inputs={}),
                                  pending_unit=None, budget=lambda *args: None)
            h = SimpleNamespace(_router_closed=lambda: None)
            with (patch.object(isolation, 'paused'), patch.object(smoke, '_sealed', return_value={}),
                  patch.object(ticket, 'command', return_value=(None, [], '0'*64)),
                  patch.object(controller.native_worker, 'run_worker') as start,
                  self.assertRaisesRegex(panel.Invalid, 'invalid native capture: A1')):
                controller._panel(h, win, None, None, [])
            self.assertEqual(start.call_count, 1)
            self.assertFalse((run/'panel.json').exists())

    def test_one_changed_materialized_score_prevents_the_next_two_launches(self):
        profile = residency.encode_profile(list(range(residency.PAIRS)))
        reference = _Renderer()
        diagnostic = _plan(profile, reference)
        a = list(b'The sum is 42')
        files = _bundles(diagnostic, reference, [a, list(diagnostic['marker'].encode()), a, a[:1], [65]])
        files['B1']['head'] = _flip(files['B1']['head'], 1, 4)
        seals = _seals(diagnostic, files)['arms']
        launches = []
        reserves = []
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            work = run/'comparison'
            work.mkdir()
            plan = dict(diagnostic=diagnostic, inputs={}, argv=['--guarded'], router={'invocation': 'old'})
            smoke._durable(work/'router-before.json', plan['router'])
            win = SimpleNamespace(plan=plan, run=run, work=work, pending_unit=None,
                                  budget=lambda reserve=0: reserves.append(reserve))
            h = SimpleNamespace(_router_closed=lambda: None)

            def capture(window, binary, argv, digest, count, *, arm):
                launches.append((arm, binary.name, argv[-3], digest, count))
                (work/arm).mkdir()

            def proof(run, plan, arm, earlier, seal):
                return dict(arm=arm, seals=seal), files[arm]

            records = []
            with (patch.object(isolation, 'paused'), patch.object(guard, 'owned'),
                  patch.object(controller.native_worker, 'run_worker', capture),
                  patch.object(controller.native_capture, 'seal', lambda p: seals[p.name]),
                  patch.object(result, 'arm_proof', proof),
                  patch.object(controller.native_comparison.coding, 'grade', side_effect=AssertionError('early grade'))):
                difference = controller._panel(h, win, profile, reference, records)
                observed = result.replay(run, plan, dict(records=records, difference=difference), profile, reference)
                self.assertEqual(observed['outcome'], 'mismatch')
                self.assertEqual((difference['field'], difference['position']), ('head', 4))
                with self.assertRaisesRegex(RuntimeError, 'not parity'):
                    result.replay(run, plan, dict(records=records, difference=None), profile, reference)
            self.assertEqual([x for x in reserves if x], [800, 600])
            self.assertEqual(launches, [(arm, ticket.IMAGES[role], str(work/arm/'boundary.jsonl'),
                                        diagnostic['binaries'][role], 5)
                                       for arm, role in (('A1', 'reference'), ('B1', 'native'))])


class HostProof(unittest.TestCase):
    def test_return_needs_new_router_idle_lane_known_answer_and_both_pollers(self):
        def owner(name, index):
            return dict(unit=name, invocation=f'{index:032x}', group='/group/'+name, inode=index)

        old = dict(owner('worker.service', 1), boot='boot')
        new = dict(owner('worker.service', 2), boot='boot')
        router = owner('picker.service', 3)
        resumed = owner('picker.service', 4)
        plan = dict(boot='boot', at=90, predecessor=old, router=router, diagnostic={},
                    issue=ticket.ISSUE, track=ticket.TRACK, seconds=ticket.CAP, recovery=guard.RESERVE,
                    minimum_s=ticket.MINIMUM, arm_s=ticket.ARM_SECONDS)
        captured = dict(records=[dict(arm='A1', seals={})], difference={'field': 'head'})
        attempt = dict(plan=guard.digest(plan), issue=201, track=ticket.TRACK, boot='boot', seconds=1080, at=101)
        elected = dict(owner=new, router=resumed, alias='qwen4-256k')
        answer = dict(model='qwen4-256k', answer_sha256=guard.digest(smoke.PUBLIC_ANSWER),
                      finish_reason='stop', prompt_tokens=35, completion_tokens=3)
        collectors = [{name: owner(name, i+offset) for i, name in enumerate(isolation.POLLERS)}
                      for offset in (5, 7)]
        docs = {'plan.json': plan, 'attempt.json': attempt, 'comparison/panel.json': captured,
                'admission-start.json': dict(at=95, boot='boot', plan=attempt['plan']),
                'comparison/before.json': old, 'comparison/restored.json': new,
                'comparison/router-before.json': router, 'comparison/router-after.json': resumed,
                'comparison/router-closed.json': dict(at=103),
                'comparison/verified.json': dict(owner=new, idle=True, restarted=True),
                'recovery/stock.json': dict(elected, lane='idle'),
                'recovery/verified.json': dict(elected, public=answer, at=150),
                'recovery/pollers.json': dict(before=collectors[0], after=collectors[1], start=102, end=146)}
        with (tempfile.TemporaryDirectory() as tmp, patch.object(guard, 'clock', return_value=145),
              patch.object(guard, 'owned'), patch.object(result, '_host', return_value=dict(observer_warning=False))):
            run = Path(tmp)
            (run/'comparison').mkdir()
            (run/'recovery').mkdir()
            ledger = ticket.Ledger(run, attempt, plan)
            ledger.reserve(201, ticket.TRACK, guard.digest(plan))
            ledger.finish(True, 'rejected')
            (run/'ledger.jsonl').write_text(json.dumps(dict(event='restored', owner=new))+'\n')

            def read():
                for path, obj in docs.items():
                    (run/path).write_text(json.dumps(obj))
                return result.handback(run, plan, captured, attempt)

            with patch.object(guard, 'clock', return_value=0):
                proof = read()  # A later boot need not have the same uptime.
            self.assertTrue(proof['restored'])
            self.assertEqual((proof['ledger'], proof['returned_s']), ('rejected', 49))
            for key, change in [('recovery/stock.json', dict(lane='running')),
                                ('recovery/verified.json', dict(public=dict(answer, answer_sha256='0'*64))),
                                ('recovery/pollers.json', dict(after=collectors[0])),
                                ('recovery/pollers.json', dict(end=144)),
                                ('comparison/router-after.json', router)]:
                with self.subTest(key=key), patch.dict(docs[key], change), self.assertRaises((RuntimeError, panel.Invalid)):
                    read()

    def test_rolling_limit_is_not_a_whole_run_byte_limit(self):
        policy = result.handoff.paging
        # 2 MiB/s for 512 s: 1 GiB overall but never a burst or sustained veto.
        rows = [dict(boot='boot', end_ns=(i+1)*10**9, host=[i*512, 0]) for i in range(513)]
        first = dict(boot='boot', end_ns=10**9, pswpin=0, pswpout=0, oom_kill=0)
        paging = dict(policy_id=policy.POLICY_ID, policy_digest=policy.POLICY_DIGEST, max_gap_ns=3*10**9,
                      baseline=first, last=dict(first, end_ns=513*10**9, pswpin=512*512), page_size=4096,
                      warning=True, warning_intervals=512, max_elapsed_ns=10**9, violations=[],
                      peak_window_bytes=120 << 20, peak_interval_bytes=2 << 20)
        result._observer(paging, rows, 'boot')
        for change in (dict(peak_window_bytes=1 << 30), dict(warning_intervals=510)):
            with self.assertRaisesRegex(RuntimeError, 'summary'):
                result._observer(dict(paging, **change), rows, 'boot')
        rows[1]['host'][0] = 1 << 18
        with self.assertRaisesRegex(RuntimeError, 'observer violation'):
            result._observer(paging, rows, 'boot')

    def test_late_single_read_blocks_timing_but_is_not_worker_swap(self):
        paging = result.handoff.paging
        samples = [dict(boot='boot', end_ns=i*10**9, pswpin=int(i == 16), pswpout=0, oom_kill=0)
                   for i in range(1, 17)]
        observer = dict(policy_id=paging.POLICY_ID, policy_digest=paging.POLICY_DIGEST, max_gap_ns=3*10**9,
                        baseline=samples[0], last=samples[-1], page_size=4096, samples=15, max_elapsed_ns=10**9,
                        warning_intervals=1, warning=True, violations=[], swap_in_pages=1, swap_out_pages=0,
                        peak_window_bytes=4096, peak_interval_bytes=4096)
        trace = result.native_paging.Trace()
        trace.rows = [dict(boot=r['boot'], end_ns=r['end_ns'], host=[r['pswpin'], 0], scope=None, after=None)
                      for r in samples]
        owner = {'invocation': 'stock'}
        unit = dict(ActiveState='inactive', MainPID='0', ControlGroup='', InvocationID='')
        release = [dict(owner=owner, stopped=1)] + [
            dict(count=i, drained=True, unit=unit, sockets=[], gpu=[], memory=dict(s, mem_available_bytes=53 << 30),
                 paging={'violations': []}) for i, s in enumerate(samples[1:11], 1)]
        terminal = dict(scope=['scope'], oom=0, pswpin=1, pswpout=0)
        before = dict(samples[0], free=3 << 30, available=32 << 30, pgscan_direct=0, pgscan_kswapd=0)
        admission = dict(start=before.copy(), end=before)
        files = {'comparison/paging.json': observer, 'comparison/native-paging.json': trace.report(observer),
                 'recovery/terminal.json': terminal, 'admission.json': admission,
                 'recovery/host-final.json': dict(clean=False, end=dict(before, pswpin=1))}
        evidence = SimpleNamespace(sealed=files.__getitem__, rows=lambda path: release)
        args = (evidence, dict(boot='boot', predecessor=owner, scope=terminal['scope']),
                [dict(proof=dict(first=12, last=14))], dict(terminal=terminal, admission=admission), dict(elapsed=20))
        summary = result._host(*args)
        self.assertEqual(summary['swap_in_pages'], 1)
        self.assertEqual(summary['terminal_swap_in'], 0)
        self.assertFalse(summary['clean'])
        early = dict(release[1], drained=False, count=0, memory=dict(release[1]['memory'], end_ns=1500000000))
        release.insert(1, early)
        self.assertEqual(result._host(*args), summary)
        with self.assertRaisesRegex(RuntimeError, 'overlapping'):
            result._host(*args[:2], args[2]*2, *args[3:])
        for row, change in [(release[-1], dict(count=9)), (release[3], dict(gpu=[12])),
                            (release[0], dict(stopped=0)), (early, dict(unit=dict(unit, InvocationID='foreign'))),
                            (early, dict(paging={'violations': ['host_oom_kill']})),
                            (admission['start'], dict(free=0)), (files['recovery/host-final.json'], dict(clean=True)),
                            (samples[-1], dict(pswpout=1)), (observer, dict(warning=False))]:
            with self.subTest(change=change), patch.dict(row, change), self.assertRaises(RuntimeError):
                result._host(*args)


if __name__ == '__main__':
    unittest.main()
