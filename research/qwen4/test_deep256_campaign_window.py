"""Host-side fault injection. No systemd jobs, model traffic or GPU actions."""
from contextlib import ExitStack, nullcontext
import fcntl
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import deep256_host as h
import deep256_campaign_window as window
import run_deep256_campaign as driver


class Handoff(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.work = Path(self.stack.enter_context(tempfile.TemporaryDirectory()))
        self.plan = dict(track='duo', issue=28, profile='DUO', cfg={}, binary='hash', minimum_s=100)
        self.window = window.Window(self.work, self.plan, Mock())
        self.window.owner = self.owner = dict(unit='original', boot='boot', invocation='old')
        self.window.lane = Mock()
        self.window.host = Mock()
        self.previous = {'selected': 'stock'}

    def mock(self, obj, key, value=None, **kw):
        return self.stack.enter_context(patch.object(obj, key, return_value=value, **kw))

    def test_strict_deadline_and_grading_reserve(self):
        self.window.ends = 300
        self.window.deadline = 120
        self.mock(window, 'check_budget')
        self.mock(window, 'now', 58)
        clock = self.mock(window, 'clock', 59)
        self.assertEqual(self.window.budget(60), 61)
        clock.return_value = 60
        with self.assertRaisesRegex(window.panel.Invalid, 'insufficient measured window'):
            self.window.budget(60)
        for clock.return_value in (120, 121):
            with self.assertRaises(h.Blocked):
                self.window.budget(60)

    def exercise_observer(self, *, reads=2, writes=0, violations=(), restored=True):
        self.mock(window, 'operator')
        self.mock(h.guard, 'locks', nullcontext())
        self.mock(window, 'stock', self.owner)
        self.mock(h, 'window', nullcontext())
        self.window.restored = restored
        self.mock(self.window, 'budget', 200)
        host = self.window.host
        host.paging.base = dict(boot='boot')
        host.finish.return_value = dict(violations=violations, swap_in_pages=reads, swap_out_pages=writes,
                                        warning=bool(reads or writes))
        self.mock(window.safety, 'Host', host)
        ledger = self.window.ledger
        ledger.boot = 'boot'
        ledger.reserve.return_value = dict(at=window.clock())
        def finish(ok, outcome):
            if outcome == 'unsafe':
                raise RuntimeError('campaign stopped')
        ledger.finish.side_effect = finish
        return self.window.execute(lambda win: {'rate': 100})

    def test_late_host_warning_discards_a_complete_score_but_not_the_queue(self):
        with self.assertRaisesRegex(window.panel.Invalid, 'host paging contaminated'):
            self.exercise_observer()
        self.window.ledger.finish.assert_called_once_with(True, 'rejected')
        self.assertEqual(json.loads((self.window.work/'paging.json').read_text())['swap_in_pages'], 2)

    def test_observer_failure_overrules_warning(self):
        with self.assertRaisesRegex(RuntimeError, 'campaign stopped'):
            self.exercise_observer(violations=['sampling_gap'])
        self.window.ledger.finish.assert_called_once_with(True, 'unsafe')

    def test_worker_failure_overrules_warning(self):
        self.window.unsafe = True
        with self.assertRaisesRegex(RuntimeError, 'campaign stopped'):
            self.exercise_observer()
        self.window.ledger.finish.assert_called_once_with(True, 'unsafe')

    def test_lost_recovery_overrules_warning(self):
        with self.assertRaisesRegex(RuntimeError, 'campaign stopped'):
            self.exercise_observer(restored=False)
        self.window.ledger.finish.assert_called_once_with(False, 'unsafe')

    def test_page_out_cannot_be_a_late_read_exception(self):
        with self.assertRaisesRegex(RuntimeError, 'campaign stopped'):
            self.exercise_observer(writes=1)
        self.window.ledger.finish.assert_called_once_with(True, 'unsafe')

    def test_clean_return_keeps_score(self):
        self.assertEqual(self.exercise_observer(reads=0), {'rate': 100})
        self.window.ledger.finish.assert_called_once_with(True, 'completed')

    def test_reject_input_replacement_before_handoff(self):
        path = self.work/'engine'
        path.write_text('a')
        data = dict(self.plan, inputs={str(path): driver._bind(path)}, commit='source', cfg={'exe': str(path)})
        self.mock(driver, 'revision', 'source')
        path.write_text('b')
        with self.assertRaisesRegex(h.Blocked, 'input drift'):
            driver.revalidate(data)
        data['inputs'][str(path)] = driver._bind(path)
        self.mock(h.rt, 'picker_authority', h.OLD)
        with self.assertRaisesRegex(h.Blocked, 'binary changed'):
            driver.revalidate(data)

    def hooks(self, *, real_lease=False):
        self.window.work.mkdir()
        if not real_lease:
            self.mock(h.guard, 'locks', nullcontext())
        self.operator = self.mock(window, 'operator')
        self.mock(h.hr, 'outgoing')
        self.mock(h.hr, 'assert_switch_lease')
        self.mock(h.rt, 'boot_id', 'boot')
        self.mock(h.rt, 'selected_local_state', self.previous)
        self.mock(h.rt, 'picker_authority', h.OLD)
        self.mock(h, '_private_router', nullcontext())
        self.mock(h, 'attest')
        self.mock(h, 'same_owner')
        self.mock(h, 'live_key', 'private')
        self.mock(h, 'check_api')
        self.mock(h, 'clients')
        self.mock(h, 'unowned')
        self.mock(self.window, 'budget', 200)
        self.unit = self.mock(h.rt, 'unit_info', {'ActiveState': 'inactive'})
        self.restored = dict(self.owner, invocation='new')
        self.admit = self.mock(h, 'admit', side_effect=[({}, self.owner), ({}, self.restored), ({}, self.restored)])
        self.release = self.mock(h, 'release', side_effect=h.Blocked('settle failure'))
        self.restore = self.mock(h, 'restore', self.restored)
        self.settle = self.mock(h, 'settle')
        self.mock(h, 'selected')
        self.mock(h, 'status')

    def test_independent_ticket_rejects_replaced_stock_before_claim(self):
        self.plan.update(predecessor=self.owner)
        self.mock(window, 'operator')
        self.mock(h.guard, 'locks', nullcontext())
        self.mock(window, 'stock', dict(self.owner, invocation='replacement'))
        with self.assertRaisesRegex(h.Blocked, 'changed between windows'):
            self.window.execute(Mock())
        self.window.ledger.reserve.assert_not_called()
        self.assertFalse(self.window.work.exists())

    def test_generation_change_after_review_never_reserves_or_stops(self):
        self.plan.update(after_paging='a'*64, predecessor=self.owner)
        self.mock(window, 'operator')
        self.mock(h.guard, 'locks', nullcontext())
        self.mock(window, 'stock', dict(self.owner, invocation='replacement'))
        stop = self.mock(h, 'window')
        with self.assertRaisesRegex(h.Blocked, 'changed between windows'):
            self.window.execute(Mock())
        self.window.ledger.reserve.assert_not_called()
        stop.assert_not_called()

    def test_review_refuses_different_live_generation_before_opening_remainder(self):
        import os
        import sys
        run = self.work/'public-4-JC0kdM78'
        run.mkdir(mode=0o700)
        (run/'comparison').mkdir()
        h.save(run/'plan.json', dict(issue=4, campaign=str(self.work), run=str(run), track='cuda-down'))
        h.save(run/'comparison/restored.json', self.owner)
        self.stack.enter_context(patch.dict(os.environ, DEEP256_CAMPAIGN_DIR=str(self.work),
                                           INFER_DATA_DIR=str(self.work.parent.parent)))
        self.stack.enter_context(patch.object(sys, 'argv', ['driver', str(run), '--review-paging', 'a'*64]))
        self.stack.enter_context(patch.object(h, 'D', self.work))
        self.mock(driver.os, 'umask')
        self.mock(driver.gpu_data_root, 'require_shared_data_root')
        self.mock(window, 'operator')
        self.mock(h.guard, 'locks', nullcontext())
        self.mock(driver.policy.Lane, 'check')
        self.mock(window, 'stock', dict(self.owner, invocation='replacement'))
        journal = self.mock(driver.policy, 'locked')
        with self.assertRaisesRegex(h.Blocked, 'reviewed generation changed'):
            driver.main()
        journal.assert_not_called()

    def test_combination_reduction_cannot_request_a_live_window(self):
        import os
        import sys
        run = self.work/'public-18-ABcd1234'
        run.mkdir(mode=0o700)
        self.stack.enter_context(patch.dict(os.environ, DEEP256_CAMPAIGN_DIR=str(self.work)))
        self.stack.enter_context(patch.object(sys, 'argv', ['driver', str(run), '--issue', '18',
                                                         '--track', 'combined', '--execute']))
        self.stack.enter_context(patch.object(h, 'D', self.work))
        self.stack.enter_context(patch.dict(os.environ, INFER_DATA_DIR=str(self.work.parent.parent)))
        self.mock(driver.gpu_data_root, 'require_shared_data_root')
        lease = self.mock(driver.policy, 'locked')
        self.mock(driver.os, 'umask')
        with self.assertRaisesRegex(h.Blocked, 'no authorized live combination'):
            driver.main()
        lease.assert_not_called()
        self.assertEqual(list(run.iterdir()), [])

    def test_retry_replay_cannot_request_a_lease_or_run_without_its_own_anchor(self):
        import os
        import sys
        run = self.work/'public-27-ABcd1234'
        run.mkdir(mode=0o700)
        self.stack.enter_context(patch.object(h, 'D', self.work))
        self.stack.enter_context(patch.dict(os.environ, INFER_DATA_DIR=str(self.work.parent.parent)))
        self.mock(driver.gpu_data_root, 'require_shared_data_root')
        lease = self.mock(driver.policy, 'locked')
        self.mock(driver.os, 'umask')
        for args in (['retry-route', '--source-digest', 'a'*64, '--execute'], ['retry-route'],
                     ['retry-route', '--after-paging', 'b'*64], ['effort', '--source-digest', 'a'*64]):
            with self.subTest(args=args), patch.object(sys, 'argv', ['driver', str(run), '--issue', '27',
                                                                     '--track', *args]):
                with self.assertRaisesRegex(h.Blocked, 'offline source digest'):
                    driver.main()
        lease.assert_not_called()
        self.assertEqual(list(run.iterdir()), [])

    def test_stability_cannot_skip_either_prior_ledger_or_repurpose_other_tracks(self):
        import os
        import sys
        run = self.work/'public-29-ABcd1234'
        run.mkdir(mode=0o700)
        self.stack.enter_context(patch.object(h, 'D', self.work))
        self.stack.enter_context(patch.dict(os.environ, INFER_DATA_DIR=str(self.work.parent.parent)))
        self.mock(driver.gpu_data_root, 'require_shared_data_root')
        lease = self.mock(driver.policy, 'locked')
        self.mock(driver.os, 'umask')
        for args in (['mtp-stability'], ['mtp-stability', '--stability-parent', 'a'*64],
                     ['mtp-stability', '--after-paging', 'b'*64], ['duo', '--stability-parent', 'c'*64],
                     ['draft-costs', '--after-paging', 'b'*64, '--stability-parent', 'c'*64],
                     ['draft-costs', '--policy-parent', 'a'*64, '--stability-parent', 'c'*64],
                     ['draft-costs', '--policy-parent', 'a'*64, '--after-paging', 'b'*64],
                     ['route-capture', '--after-paging', 'b'*64, '--stability-parent', 'c'*64],
                     ['route-capture', '--policy-parent', 'a'*64, '--stability-parent', 'c'*64],
                     ['route-capture', '--policy-parent', 'a'*64, '--after-paging', 'b'*64],
                     ['minimum-one', '--after-paging', 'b'*64, '--stability-parent', 'c'*64],
                     ['minimum-one', '--policy-parent', 'a'*64, '--stability-parent', 'c'*64],
                     ['minimum-one', '--policy-parent', 'a'*64, '--after-paging', 'b'*64],
                     ['mtp-stability', '--policy-parent', 'a'*64, '--after-paging', 'b'*64, '--stability-parent', 'c'*64]):
            with self.subTest(args=args), patch.object(sys, 'argv', ['driver', str(run), '--issue', '29',
                                                                     '--execute', '--track', *args]):
                with self.assertRaisesRegex(h.Blocked, 'wrong campaign ledger fingerprints'):
                    driver.main()
        lease.assert_not_called()
        self.assertEqual(list(run.iterdir()), [])

    def test_quad_bracket_refused_before_window_or_lease(self):
        import deep256_campaign_width as width
        import deep256_campaign_guard as guard
        bounds = width._schedule(window.Profile.QUAD)
        plan = dict(track='quad', seconds=guard.CAPS['quad'], recovery=guard.RESERVE, **bounds)
        self.mock(driver, 'revalidate')
        self.mock(driver.signal, 'signal')
        start = self.mock(driver, 'Window')
        with self.assertRaisesRegex(h.Blocked, 'minimum useful bracket will not fit'):
            driver.launch(self.work, plan, None, None, width)
        start.assert_not_called()

    def test_return_proof_precedes_first_shared_request_after_restore(self):
        self.hooks(real_lease=True)
        self.release.side_effect = None
        locks = [self.work/name for name in ('coordinator', 'switch')]
        for path in locks:
            path.touch()
        self.stack.enter_context(patch.object(h.guard, 'LOCKS', locks))
        self.stack.enter_context(patch.dict(os.environ, INFER_DATA_DIR=str(self.work)))
        self.mock(h.guard, 'cmd', f'INFER_DATA_DIR={self.work}\n')
        with locks[1].open() as client:
            def request():
                fcntl.flock(client, fcntl.LOCK_SH | fcntl.LOCK_NB)

            def verify_picker():
                self.assertTrue((self.window.work/'restored.json').exists())
                with self.assertRaises(BlockingIOError):
                    request()

            self.operator.side_effect = verify_picker
            with h.window(self.work, self.window.work, campaign=self.window):
                pass
            request()
            self.assertEqual(h.guard.load(self.window.work/'verified.json'),
                             dict(owner=self.restored, restarted=True, idle=True))
            self.assertTrue(self.window.restored)

    def reconnect(self, pending):
        admit = h.admit
        self.hooks()
        self.release.side_effect = None
        self.admit.side_effect = admit
        self.mock(h, '_router_owner', {'invocation': 'router'})
        self.mock(h, 'client_inventory', side_effect=['', *pending])
        self.mock(h.time, 'sleep')
        return self.mock(h, '_selected_worker', side_effect=[({}, self.owner)] + [({}, self.restored)]*4)

    def test_reconnect_after_router_restart_requires_fresh_idle_checks(self):
        client = 'ESTAB 0 0 127.0.0.1:8090 127.0.0.1:30211\n'
        self.reconnect([client, '', '', client, '', ''])
        with h.window(self.work, self.window.work, campaign=self.window):
            pass
        self.assertEqual(h.guard.load(self.window.work/'verified.json')['owner'], self.restored)

    def test_return_never_waits_out_a_backend_client(self):
        self.reconnect(['ESTAB 0 0 127.0.0.1:8090 127.0.0.1:30211\n'
                        'ESTAB 0 0 127.0.0.1:8080 127.0.0.1:30212\n'])
        with self.assertRaisesRegex(h.Blocked, 'foreign client'), h.window(
                self.work, self.window.work, campaign=self.window):
            pass
        self.assertFalse((self.window.work/'verified.json').exists())
        self.window.lane.transition.assert_called_with('blocked')

    def test_router_replacement_during_drain_is_not_a_clean_return(self):
        self.reconnect(['ESTAB 0 0 127.0.0.1:8090 127.0.0.1:30211\n', ''])
        h._router_owner.side_effect = [{'invocation': 'first'}, {'invocation': 'other'}]
        with self.assertRaisesRegex(h.Blocked, 'router replaced'), h.window(
                self.work, self.window.work, campaign=self.window):
            pass
        self.assertFalse((self.window.work/'verified.json').exists())

    def test_reconnect_never_hides_a_new_generation(self):
        selected = self.reconnect(['ESTAB 0 0 127.0.0.1:8090 127.0.0.1:30211\n', ''])
        selected.side_effect = [({}, self.owner), ({}, self.restored), ({}, dict(self.restored, invocation='other'))]
        with self.assertRaisesRegex(h.Blocked, 'worker replaced'), h.window(
                self.work, self.window.work, campaign=self.window):
            pass
        self.assertFalse((self.window.work/'restored.json').exists())

    def test_changed_generation_at_final_check_never_gets_a_receipt(self):
        self.hooks()
        self.release.side_effect = None
        self.admit.side_effect = [({}, self.owner), ({}, self.restored), ({}, dict(self.restored, invocation='other'))]
        with self.assertRaisesRegex(h.Blocked, 'unverified return'), h.window(
                self.work, self.window.work, campaign=self.window):
            pass
        self.assertFalse((self.window.work/'verified.json').exists())
        self.assertFalse(self.window.restored)

    def test_stop_succeeded_before_settle_failure(self):
        self.hooks()
        with self.assertRaisesRegex(h.Blocked, 'settle failure'), h.window(self.work, self.window.work, campaign=self.window):
            self.fail('continued experiment after settle error')
        self.release.assert_called_once()
        self.settle.assert_called_once()
        self.restore.assert_called_once_with(self.previous)
        self.assertTrue(self.window.unsafe)
        self.assertEqual(json.loads((self.window.work/'restored.json').read_text()), self.restored)

    def test_failed_worker_or_probe_settle_cannot_reselect_stock(self):
        self.hooks()
        self.release.side_effect = None
        self.admit.side_effect = [({}, self.owner), h.Blocked('unverified return')]
        with self.assertRaisesRegex(h.Blocked, 'unverified return'), h.window(self.work, self.window.work, campaign=self.window):
            self.window.begin_unit('candidate')
            with self.assertRaisesRegex(h.Blocked, 'unmatched trial release'):
                self.window.end_unit('different')
            raise h.Blocked('settle timed out')
        self.restore.assert_not_called()
        self.window.lane.transition.assert_called_with('blocked')
        self.assertFalse((self.window.work/'restored.json').exists())

    def test_late_counter_failure_after_proven_drain_still_restores(self):
        self.hooks()
        self.release.side_effect = None
        with self.assertRaisesRegex(h.Blocked, 'counter'), h.window(self.work, self.window.work, campaign=self.window):
            self.window.begin_unit('candidate')
            self.window.end_unit('candidate')
            raise h.Blocked('counter changed')
        self.restore.assert_called_once_with(self.previous)
        self.window.lane.transition.assert_called_with('idle')

    def test_denied_stop_never_replaces_active_predecessor(self):
        self.hooks()
        self.unit.return_value = {'ActiveState': 'active'}
        self.admit.side_effect = [({}, self.owner), ({}, self.owner), ({}, self.owner)]
        with self.assertRaisesRegex(h.Blocked, 'settle failure'), h.window(self.work, self.window.work, campaign=self.window):
            self.fail('continued experiment after denied stop')
        self.settle.assert_not_called()
        self.restore.assert_not_called()

    def test_foreign_return_stays_blocked(self):
        self.hooks()
        self.release.side_effect = None
        self.admit.side_effect = [({}, self.owner), ({}, dict(self.restored, invocation='foreign'))]
        with self.assertRaisesRegex(h.Blocked, 'expected generation'), h.window(self.work, self.window.work, campaign=self.window):
            pass
        self.window.lane.transition.assert_called_with('blocked')
        self.assertFalse((self.window.work/'restored.json').exists())

    def test_unstable_release_prevents_reselection(self):
        self.hooks()
        self.settle.side_effect = h.Blocked('unproven drain')
        self.admit.side_effect = [({}, self.owner), h.Blocked('no stock')]
        with self.assertRaisesRegex(h.Blocked, 'no stock'), h.window(self.work, self.window.work, campaign=self.window):
            self.fail('continued experiment')
        self.restore.assert_not_called()
        self.window.lane.transition.assert_called_with('blocked')

    def test_failed_router_restart_cannot_greenlight_return(self):
        self.hooks()
        self.release.side_effect = None
        self.admit.side_effect = [({}, self.owner), OSError('router offline')]
        with self.assertRaisesRegex(OSError, 'router offline'), h.window(self.work, self.window.work, campaign=self.window):
            pass
        self.restore.assert_called_once()
        self.window.lane.transition.assert_called_with('blocked')

    def monitor(self):
        mon = window.Monitor.__new__(window.Monitor)
        mon.lock = threading.Lock()
        mon.changed = threading.Condition(mon.lock)
        mon.current, mon.sent, mon.port = {}, set(), None
        mon.aborted = False
        mon.admissions = None
        mon.profile_id = window.Profile.DUO
        mon.budget = lambda: 5
        return mon

    def test_admission_wait_ignores_stale_partial_and_duplicate_slot_messages(self):
        mon = self.monitor()
        mon.profile_id = window.Profile.QUAD
        mon.log = self.work/'engine.log'
        mon.sent = {45001, 45002, 45003, 45004}
        mon.port = frozenset(mon.sent)
        old = b'strata batch: slot 0 takes 2070 tokens (copied in 1.0 ms)\n'
        mon.log.write_bytes(old)
        first = b'strata batch: slot 1 takes 2071 tokens (copied in 1.1 ms)\n'
        second = b'strata batch: slot 2 takes 2070 tokens (copied in 1.2 ms)\n'
        third = b'strata batch: slot 3 takes 2070 tokens (copied in 1.3 ms)\n'
        chunks = iter((old+first+first+second[:15], second, third))
        mon.offset = 0

        def next_chunk(timeout):
            data = next(chunks)
            mon.offset += len(data) - (15 if data == second else 0)
            mon.changed.release()
            try:
                mon._observe_log(data)
            finally:
                mon.changed.acquire()
            return True

        with mon.changed, patch.object(mon.changed, 'wait', side_effect=next_chunk) as tick:
            mon._wait_admission()
        self.assertEqual(tick.call_count, 3)
        self.assertIsNone(mon.admissions)

    def test_expired_admission_cannot_sample_or_credit_an_idle_wave(self):
        mon = self.monitor()
        mon.log = self.work/'engine.log'
        mon.log.touch()
        mon.sent = {45001, 45002}
        mon.port = frozenset(mon.sent)
        get = self.mock(h, 'request')
        with patch.object(mon.changed, 'wait_for', side_effect=[True, False]):
            with self.assertRaisesRegex(window.panel.Invalid, 'missed native'):
                mon.slots('key', wait_busy=True)
        get.assert_not_called()

    def test_busy_sample_binds_all_sent_ports_through_one_authenticated_get(self):
        mon = self.monitor()
        mon.log = self.work/'engine.log'
        mon.log.touch()
        mon.offset = 0

        def admit(timeout):
            line = b'strata batch: slot 0 takes 2071 tokens (copied in 2.7 ms)\n'
            mon.offset += len(line)
            mon.changed.release()
            try:
                mon._observe_log(line)
            finally:
                mon.changed.acquire()
            return True

        self.mock(mon.changed, 'wait', side_effect=admit)
        mon.sent = {45001, 45002}
        mon.port = frozenset(mon.sent)
        lines = [f'ESTAB 0 0 127.0.0.1:8080 127.0.0.1:{port}' for port in mon.sent]
        inventory = self.mock(h, 'client_inventory', '\n'.join(lines))
        rows = [dict(id=i, is_processing=True, n_ctx=131072) for i in range(2)]
        get = self.mock(h, 'request', rows)
        self.assertEqual(mon.slots('key', wait_busy=True)[2], rows)
        get.assert_called_once_with(8080, '/slots', 'key', timeout=2)
        self.assertEqual(inventory.call_count, 2)
        inventory.side_effect = ['\n'.join(lines), lines[0]]
        with self.assertRaisesRegex(h.Blocked, 'missing diagnostic connection'):
            mon.slots('key', wait_busy=True)
        inventory.side_effect = None
        inventory.return_value = lines[0]
        with self.assertRaisesRegex(h.Blocked, 'missing diagnostic connection'):
            mon.slots('key', wait_busy=True)
        self.assertEqual(get.call_count, 2)

    def test_aborted_wave_cannot_open_another_generation_or_observe_busy(self):
        mon = self.monitor()
        mon.abort()
        with self.assertRaisesRegex(h.Blocked, 'cancelled'):
            mon.chat('key', {})
        with self.assertRaisesRegex(h.Blocked, 'incomplete diagnostic sends'):
            mon.slots('key', wait_busy=True)

    def test_abort_interrupts_only_owned_sockets(self):
        mon = self.monitor()
        for i in range(5):
            sock, peer = socket.socketpair()
            self.addCleanup(sock.close)
            self.addCleanup(peer.close)
            peer.settimeout(.1)
            if i < 4:
                mon.current[i] = sock
            else:
                mon.abort()
                for owned in mon.current.values():
                    self.assertEqual(owned.recv(1), b'')
                sock.sendall(b'x')
                self.assertEqual(peer.recv(1), b'x')

    def test_expired_wave_deadline_cannot_open_another_socket(self):
        mon = self.monitor()
        self.mock(h, 'clients')
        connect = self.mock(window.http.client.HTTPConnection, 'connect')
        with self.assertRaisesRegex(h.Blocked, 'connection deadline'):
            mon.chat('key', {}, deadline=window.now()-1)
        connect.assert_not_called()

    def test_denied_connect_publishes_no_port(self):
        mon = self.monitor()
        self.mock(h, 'clients')
        self.mock(window.http.client.HTTPConnection, 'connect', side_effect=TimeoutError())
        with self.assertRaises(TimeoutError):
            mon.chat('key', {})
        self.assertEqual(mon.current, {})
        self.assertIsNone(mon.port)
