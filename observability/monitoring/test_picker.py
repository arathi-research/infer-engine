"""Offline switch boundaries. All HTTP traffic stays on ephemeral test ports."""
from contextlib import contextmanager, nullcontext
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from monitoring import picker, sealed
from observe import fetch


class Handoff(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.key = Path(tmp.name) / 'worker.key'
        self.key.touch(mode=0o600)
        self.key.write_text('synthetic')
        self.model = 'qwen4-strata-256k'
        self.worker = ('first', '123')
        self.received = []
        self.api = SimpleNamespace(shared_handoff_lease=nullcontext,
                                   persisted_selection=lambda: {'ENGINE': 'local', 'STRATA_PRESET': self.model},
                                   local_generation=lambda model: self.worker,
                                   require_local_peer=self.verify_peer)
        self.enterContext(patch.object(picker, 'router', return_value=(self.api, (self.model, 'qwen4-strata-4x128k'))))
        received = self.received

        class Worker(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                received.append((self.path, self.headers.get('Authorization')))
                self.send_response(200)
                self.send_header('Content-Type', 'text/plain' if self.path == '/metrics' else 'application/json')
                self.end_headers()
                if self.path == '/metrics':
                    self.wfile.write(b'strata:live_tok_s 120\n')
                elif self.path == '/slots':
                    self.wfile.write(json.dumps([dict(is_processing=False, n_ctx=131072, n_prompt_tokens=0)] * 4).encode())
                else:
                    self.wfile.write(b'{"requests":[],"totals":{"requests":0}}')

        server = HTTPServer(('127.0.0.1', 0), Worker)
        self.addCleanup(server.server_close)
        thread = threading.Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        self.port = server.server_port
        self.enterContext(patch.object(picker, 'HTTPConnection', side_effect=lambda host, port, timeout:
                                      http.client.HTTPConnection(host, self.port, timeout=timeout)))

    def verify_peer(self, sock, pid):
        self.assertEqual(sock.getpeername(), ('127.0.0.1', self.port))
        self.assertEqual(pid, self.worker[1])

    def test_handoff_and_same_preset_relaunch_restart_alert_grace(self):
        tracker = sealed.Selection()
        state = {'ENGINE': 'local', 'STRATA_PRESET': self.model, 'LOCAL_INVOCATION': 'first'}
        self.api.persisted_selection = lambda: state
        with patch.object(sealed, 'time') as clock:
            clock.monotonic.side_effect = [1, 200, 202, 205, 405, 410]
            self.assertEqual(tracker.metrics()['picker_expected_native'], 1)
            self.assertEqual(tracker.metrics()['picker_generation_changed_seconds'], 199)
            self.api.shared_handoff_lease = lambda: (_ for _ in ()).throw(ConnectionError())
            self.assertEqual(tracker.metrics()['picker_handoff'], 1)
            self.api.shared_handoff_lease = nullcontext
            self.assertEqual(tracker.metrics()['picker_generation_changed_seconds'], 0)
            state['LOCAL_INVOCATION'] = 'second'
            self.assertEqual(tracker.metrics()['picker_generation_changed_seconds'], 0)
            self.assertEqual(tracker.metrics()['picker_generation_changed_seconds'], 200)
            state['STRATA_PRESET'] = 'qwen4-35b-a3b'
            result = tracker.metrics()
            self.assertEqual((result['picker_expected_local'], result['picker_expected_native']), (1, 0))

    def test_incompatible_worker_never_receives_native_requests(self):
        self.model = 'qwen4-35b-a3b'
        with self.assertRaises(ConnectionError):
            fetch(8080, self.key, picker=True)
        with self.assertRaises(ConnectionError):
            picker.read_worker('/metrics', 'synthetic', 1024)
        self.assertEqual(self.received, [])
        self.api.persisted_selection = lambda: {'ENGINE': 'infer'}
        with self.assertRaises(ConnectionError):
            sealed.slots('synthetic')
        self.assertEqual(self.received, [])

    def test_rotated_or_foreign_peer_gets_no_bearer(self):
        def changed(sock, pid):
            self.worker = ('replacement', '456')
        self.api.require_local_peer = changed
        with self.assertRaises(ConnectionError):
            fetch(8080, self.key, picker=True)
        self.api.require_local_peer = lambda sock, pid: self.fail_peer()
        with self.assertRaises(ConnectionError):
            sealed.slots('synthetic')
        self.assertEqual(self.received, [])

    @staticmethod
    def fail_peer():
        raise ConnectionError('foreign peer')

    def test_switch_gap_and_resume_without_restarting(self):
        @contextmanager
        def switching():
            raise ConnectionError('handoff')
            yield

        self.assertIn(b'120', picker.read_worker('/metrics', 'synthetic', 1024))
        self.api.shared_handoff_lease = switching
        with self.assertRaises(ConnectionError):
            sealed.slots('synthetic')
        self.api.shared_handoff_lease = nullcontext
        self.worker = ('second', '456')
        self.model = 'qwen4-strata-4x128k'
        self.assertEqual(sealed.slots('synthetic')['picker_slots'], 4)
        self.assertEqual(fetch(8080, self.key, picker=True)['totals']['requests'], 0)
        self.assertEqual(self.received, [(p, 'Bearer synthetic') for p in
                                        ('/metrics', '/slots', '/metrics?requests=all')])
