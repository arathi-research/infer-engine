"""Host-side fault injection. No systemd jobs, model traffic or GPU actions."""
from contextlib import ExitStack, nullcontext
import json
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
        for clock.return_value in (60, 120, 121):
            with self.assertRaises(h.Blocked):
                self.window.budget(60)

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

    def hooks(self):
        self.mock(h.guard, 'locks', nullcontext())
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
        self.admit = self.mock(h, 'admit', side_effect=[({}, self.owner), ({}, self.restored)])
        self.release = self.mock(h, 'release', side_effect=h.Blocked('settle failure'))
        self.restore = self.mock(h, 'restore', self.restored)
        self.settle = self.mock(h, 'settle')
        self.mock(h, 'selected')
        self.mock(h, 'status')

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

    def test_stop_succeeded_before_settle_failure(self):
        self.hooks()
        with self.assertRaisesRegex(h.Blocked, 'settle failure'), h.window(self.work, self.work, campaign=self.window):
            self.fail('continued experiment after settle error')
        self.release.assert_called_once()
        self.settle.assert_called_once()
        self.restore.assert_called_once_with(self.previous)
        self.assertTrue(self.window.unsafe)
        self.assertEqual(json.loads((self.work/'restored.json').read_text()), self.restored)

    def test_failed_worker_or_probe_settle_cannot_reselect_stock(self):
        self.hooks()
        self.release.side_effect = None
        self.admit.side_effect = [({}, self.owner), h.Blocked('unverified return')]
        with self.assertRaisesRegex(h.Blocked, 'unverified return'), h.window(self.work, self.work, campaign=self.window):
            self.window.begin_unit('candidate')
            with self.assertRaisesRegex(h.Blocked, 'unmatched trial release'):
                self.window.end_unit('different')
            raise h.Blocked('settle timed out')
        self.restore.assert_not_called()
        self.window.lane.transition.assert_called_with('blocked')
        self.assertFalse((self.work/'restored.json').exists())

    def test_late_counter_failure_after_proven_drain_still_restores(self):
        self.hooks()
        self.release.side_effect = None
        with self.assertRaisesRegex(h.Blocked, 'counter'), h.window(self.work, self.work, campaign=self.window):
            self.window.begin_unit('candidate')
            self.window.end_unit('candidate')
            raise h.Blocked('counter changed')
        self.restore.assert_called_once_with(self.previous)
        self.window.lane.transition.assert_called_with('idle')

    def test_denied_stop_never_replaces_active_predecessor(self):
        self.hooks()
        self.unit.return_value = {'ActiveState': 'active'}
        self.admit.side_effect = [({}, self.owner), ({}, self.owner)]
        with self.assertRaisesRegex(h.Blocked, 'settle failure'), h.window(self.work, self.work, campaign=self.window):
            self.fail('continued experiment after denied stop')
        self.settle.assert_not_called()
        self.restore.assert_not_called()

    def test_foreign_return_stays_blocked(self):
        self.hooks()
        self.release.side_effect = None
        self.admit.side_effect = [({}, self.owner), ({}, dict(self.restored, invocation='foreign'))]
        with self.assertRaisesRegex(h.Blocked, 'expected generation'), h.window(self.work, self.work, campaign=self.window):
            pass
        self.window.lane.transition.assert_called_with('blocked')
        self.assertFalse((self.work/'restored.json').exists())

    def test_unstable_release_prevents_reselection(self):
        self.hooks()
        self.settle.side_effect = h.Blocked('unproven drain')
        self.admit.side_effect = [({}, self.owner), h.Blocked('no stock')]
        with self.assertRaisesRegex(h.Blocked, 'no stock'), h.window(self.work, self.work, campaign=self.window):
            self.fail('continued experiment')
        self.restore.assert_not_called()
        self.window.lane.transition.assert_called_with('blocked')

    def test_failed_router_restart_cannot_greenlight_return(self):
        self.hooks()
        self.release.side_effect = None
        self.admit.side_effect = [({}, self.owner), OSError('router offline')]
        with self.assertRaisesRegex(OSError, 'router offline'), h.window(self.work, self.work, campaign=self.window):
            pass
        self.restore.assert_called_once()
        self.window.lane.transition.assert_called_with('blocked')

    def monitor(self):
        mon = window.Monitor.__new__(window.Monitor)
        mon.lock = threading.Lock()
        mon.changed = threading.Condition(mon.lock)
        mon.current, mon.sent, mon.port = {}, set(), None
        mon.aborted = False
        mon.profile_id = window.Profile.DUO
        mon.budget = lambda: 5
        return mon

    def test_busy_sample_binds_all_sent_ports_through_one_authenticated_get(self):
        mon = self.monitor()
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
