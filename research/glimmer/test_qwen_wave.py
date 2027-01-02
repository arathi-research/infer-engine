from contextlib import closing, contextmanager, redirect_stderr
from http.client import HTTPConnection, RemoteDisconnected
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
import json
from queue import Queue
import socket
from threading import Event, Lock, Thread
from time import monotonic
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from qwen_wave import _adapter, run_control


_CHAT = '/v1/chat/completions'
_BODY = {'model': 'qwen4-strata-256k', 'messages': [{'role': 'user', 'content': 'fixture'}]}
_EVENT = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"type":"function"}]}}]}\n\n'
_DONE = b'data: [DONE]\n\n'


class _Trial(BaseHTTPRequestHandler):
    timeout = 4

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.put((self.client_address, self.path, self.headers, data))
        text = data['messages'][0]['content']
        if text == 'silent':
            if not self.rfile.read(1):
                self.server.cancelled.set()
            return
        if text == 'failure':
            self.send_response_only(401)
            self.send_header('Content-Type', 'application/json')
            self.send_header('X-Private', 'private-key')
            self.end_headers()
            self.wfile.write(b'private diagnostic')
            return
        self.send_response_only(200)
        if data.get('stream'):
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.end_headers()
            self.wfile.write(_EVENT)
            if self.server.finish.wait(4):
                self.wfile.write(_DONE)
        else:
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(b'{}')


def _connect(url):
    address = urlsplit(url)
    return HTTPConnection(address.hostname, address.port, timeout=2)


def _send(client, token, body, route=_CHAT, **headers):
    payload = body if isinstance(body, bytes) else json.dumps(body).encode()
    client.request('POST', route, payload, {'Authorization': 'Bearer ' + token,
                                           'Content-Type': 'application/json', **headers})


@contextmanager
def _post(url, token, body, **options):
    with closing(_connect(url)) as client:
        _send(client, token, body, **options)
        with client.getresponse() as response:
            yield response


class Control(unittest.TestCase):
    def setUp(self):
        self.mon = SimpleNamespace(live=False, owner={'unit': 'fixture'}, lock=Lock(), port=None,
                                   check=self.check_monitor)
        self.inventory = []
        self.failed = Event()
        self.h = SimpleNamespace(MODEL='private-upstream', clients=self.clients)
        self.trial = self.enterContext(ThreadingHTTPServer(('127.0.0.1', 0), _Trial))
        self.trial.requests = Queue()
        self.trial.finish = Event()
        self.trial.cancelled = Event()
        thread = Thread(target=self.trial.serve_forever, args=(0.05,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.trial.shutdown)
        self.addCleanup(self.trial.finish.set)
        # Never bind or contact a service port, even when running on the trial host.
        self.enterContext(patch('qwen_wave.HTTPConnection', self.connect_trial))

    def check_monitor(self):
        if self.failed.is_set():
            raise RuntimeError('private diagnostic')

    def clients(self):
        self.inventory.append((self.mon.lock.locked(), self.mon.port))

    def connect_trial(self, host, port, *, timeout):
        self.assertEqual((host, port), ('127.0.0.1', 8080))
        return HTTPConnection(*self.trial.server_address, timeout=timeout)

    def adapter(self, timeout=5):
        return _adapter(self.h, self.mon, 'private-key', monotonic() + timeout)

    def test_native_stream_registered_until_completion_and_next_request_serialized(self):
        tool = {'type': 'function', 'function': {'name': 'read', 'parameters': {'type': 'object'}}}
        body = _BODY | {'stream': True, 'tools': [tool]}
        self.mon.budget = lambda: 5
        self.mon.current = {}
        with self.adapter() as (url, token), closing(_connect(url)) as next_client:
            self.assertNotEqual(token, 'private-key')
            with _post(url, token, body, Cookie='other') as response:
                self.assertEqual(response.read(len(_EVENT)), _EVENT)
                peer, path, headers, data = self.trial.requests.get(timeout=2)
                self.assertEqual(peer, ('127.0.0.1', self.mon.port))
                self.assertEqual(self.mon.current[self.mon.port].getsockname(), peer)
                self.assertEqual(path, _CHAT)
                self.assertEqual(headers['Authorization'], 'Bearer private-key')
                self.assertNotIn('Cookie', headers)
                self.assertEqual(data, body | {'model': self.h.MODEL})
                _send(next_client, token, _BODY)
                self.trial.finish.set()
                self.assertEqual(response.read(), _DONE)
            with next_client.getresponse() as response:
                self.assertEqual(response.read(), b'{}')
        self.assertEqual(self.inventory, [(True, None), (True, None)])
        self.assertEqual(self.mon.current, {})
        self.assertIsNone(self.mon.port)
        with self.assertRaises(ConnectionRefusedError):
            socket.create_connection(('127.0.0.1', urlsplit(url).port), timeout=1)

    def test_bad_route_token_alias_and_ambiguous_chat_never_open_trial_connection(self):
        with self.adapter() as (url, token):
            duplicate = b'{"model":"other",' + json.dumps(_BODY).encode()[1:]
            for key, body, options, status in (
                ('private-key', _BODY, {}, 401), (token, _BODY, {'route': '/slots'}, 404),
                (token, _BODY | {'model': self.h.MODEL}, {}, 400),
                (token, _BODY | {'model': 'qwen4-iq4-xs'}, {}, 400),
                (token, _BODY | {'tools': [{'type': 'web_search'}]}, {}, 400),
                (token, duplicate, {}, 400), (token, _BODY, {'Transfer-Encoding': 'chunked'}, 400),
            ):
                with _post(url, key, body, **options) as response:
                    self.assertEqual(response.status, status)
        self.assertEqual(self.inventory, [])

    def test_error_reply_is_empty_and_does_not_forward_upstream_headers(self):
        body = _BODY | {'messages': [{'role': 'user', 'content': 'failure'}]}
        with self.adapter() as (url, token), _post(url, token, body) as response:
            self.assertEqual((response.status, response.read()), (502, b''))
            self.assertNotIn('X-Private', response.headers)
        self.assertIsNone(self.mon.port)

    def test_deadline_and_shutdown_interrupt_a_silent_trial_and_release_ownership(self):
        body = _BODY | {'messages': [{'role': 'user', 'content': 'silent'}]}
        for expire in (False, True):
            self.trial.cancelled.clear()
            with self.adapter(0.5 if expire else 5) as (url, token):
                client = self.enterContext(closing(_connect(url)))
                _send(client, token, body)
                self.trial.requests.get(timeout=2)
                if expire:
                    self.assertTrue(self.trial.cancelled.wait(2))
            self.assertTrue(self.trial.cancelled.wait(2))
            self.assertIsNone(self.mon.port)

    def test_inventory_failure_cannot_be_reported_as_an_ordinary_wrong_answer(self):
        def refused():
            raise RuntimeError('private diagnostic')

        self.h.clients = refused
        with redirect_stderr(StringIO()) as errors, self.assertRaises(RuntimeError) as exc:
            with self.adapter() as (url, token):
                with self.assertRaises(RemoteDisconnected), _post(url, token, _BODY):
                    self.fail('unexpected response')
        self.assertNotIn('private diagnostic', str(exc.exception) + errors.getvalue())
        self.assertTrue(self.trial.requests.empty())
        self.assertIsNone(self.mon.port)

    def test_refuse_live_monitor_and_hide_monitor_exception(self):
        self.mon.live = True
        with self.assertRaises(ValueError):
            self.enterContext(self.adapter())
        self.mon.live = False
        self.failed.set()
        with self.assertRaises(RuntimeError) as exc:
            run_control(self.h, self.mon, 'private-key', None)
        self.assertNotIn('private diagnostic', str(exc.exception))
        self.assertTrue(exc.exception.__suppress_context__)
