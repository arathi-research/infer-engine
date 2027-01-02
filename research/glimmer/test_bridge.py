from contextlib import closing, contextmanager
from http.client import HTTPConnection, IncompleteRead
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
from queue import Queue
import socket
from socketserver import ThreadingUnixStreamServer
from tempfile import TemporaryDirectory
from threading import Event, Thread
import unittest
from urllib.parse import urlsplit

from bridge import bridge


_CHAT = '/v1/chat/completions'
_BODY = {'model': 'glimmer', 'messages': [{'role': 'user', 'content': 'fixture'}]}
_EVENT = b'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"type":"function"}]}}]}\n\n'


class _Upstream(BaseHTTPRequestHandler):
    timeout = 4
    protocol_version = 'HTTP/1.1'

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.put((self.path, self.headers, data))
        if data.get('stream'):
            self.send_response_only(200)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Transfer-Encoding', 'chunked')
            self.end_headers()
            for block in (_EVENT[:6], _EVENT[6:]):
                self.wfile.write(b'%x\r\n' % len(block) + block + b'\r\n')
            if self.server.finish.wait(4):
                self.wfile.write(b'e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n')
            return
        prompt = data['messages'][0]['content']
        if prompt == 'silent':
            if not self.rfile.read(1):
                self.server.cancelled.set()
            return
        if prompt == 'redirect':
            self.send_response_only(307)
            self.send_header('Location', 'https://example.invalid/')
            self.end_headers()
            return
        self.send_response_only(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', '2')
        self.end_headers()
        self.wfile.write(b'{' if prompt == 'short' else b'{}')


def _connect(url):
    address = urlsplit(url)
    return HTTPConnection(address.hostname, address.port, timeout=2)


@contextmanager
def _post(url, key, body=_BODY, **headers):
    payload = json.dumps(body).encode()
    with closing(_connect(url)) as client:
        client.request('POST', _CHAT, payload, {'Authorization': f'Bearer {key}',
                                               'Content-Type': 'application/json', **headers})
        with client.getresponse() as response:
            yield response


def _prompt(text):
    return _BODY | {'messages': [{'role': 'user', 'content': text}]}


class Bridge(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / 'private.sock'
        self.server = self.enterContext(ThreadingUnixStreamServer(str(self.path), _Upstream))
        self.server.requests = Queue()
        self.server.finish = Event()
        self.server.cancelled = Event()
        thread = Thread(target=self.server.serve_forever, args=(0.05,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.shutdown)
        self.addCleanup(self.server.finish.set)

    def test_replaced_same_uid_server_receives_no_prompt(self):
        with bridge(self.path, peer=os.getpid()+1) as (url, key), _post(url, key) as response:
            self.assertEqual(response.status, 502)
            self.assertTrue(self.server.requests.empty())
        with bridge(self.path, peer=os.getpid()) as (url, key), _post(url, key) as response:
            self.assertEqual(response.read(), b'{}')

    def test_scoped_key_and_only_one_route(self):
        with bridge(self.path) as (url, old_key):
            self.assertRegex(url, r'^http://127\.0\.0\.1:[1-9][0-9]*/v1$')
        with self.assertRaises(ConnectionRefusedError):
            socket.create_connection(('127.0.0.1', urlsplit(url).port), timeout=1)
        with bridge(self.path) as (url, key):
            with _post(url, old_key) as response:
                self.assertEqual(response.status, 401)
            with closing(_connect(url)) as client:
                client.request('GET', _CHAT, headers={'Authorization': f'Bearer {key}'})
                self.assertGreaterEqual(client.getresponse().status, 400)
            for route in ('/slots', '/' + _CHAT, _CHAT + '?url=other', 'http://example.invalid' + _CHAT):
                with closing(_connect(url)) as client:
                    client.request('POST', route, json.dumps(_BODY),
                                   {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
                    self.assertEqual(client.getresponse().status, 404)
            for body in (_BODY | {'model': 'other'}, _BODY | {'tools': [{'type': 'web_search'}]},
                         _prompt([{'type': 'image_url', 'image_url': {'url': 'https://example.invalid/'}}])):
                with _post(url, key, body) as response:
                    self.assertEqual(response.status, 400)
        self.assertTrue(self.server.requests.empty())

    def test_only_selected_alias_reaches_upstream(self):
        qwen = _BODY | {'model': 'qwen4-iq4-xs'}
        for options, allowed, denied in (({}, _BODY, qwen), ({'target': qwen['model']}, qwen, _BODY)):
            with bridge(self.path, **options) as (url, key):
                with _post(url, key, denied) as response:
                    self.assertEqual(response.status, 400)
                with _post(url, key, allowed) as response:
                    self.assertEqual(response.read(), b'{}')
                self.assertEqual(self.server.requests.get(timeout=2)[2], allowed)
                self.assertTrue(self.server.requests.empty())

    def test_invalid_target_rejected_at_startup(self):
        for target in (None, 1, ['glimmer'], b'glimmer', 'Glimmer', 'qwen4-iq4-xs ', 'other'):
            with self.subTest(target=target), self.assertRaises(ValueError):
                self.enterContext(bridge(self.path, target=target))

    def test_ambiguous_and_oversized_requests_never_reach_unix_socket(self):
        payload = json.dumps(_BODY).encode()
        size = str(len(payload))
        with bridge(self.path) as (url, key):
            auth = ('Authorization', f'Bearer {key}')
            length = ('Content-Length', size)
            duplicate = b'{"model":"other",' + payload[1:]
            for code, fields, body in (
                (401, [length], payload), (401, [auth, auth, length], payload),
                (400, [auth, length, length], payload), (400, [auth], b''),
                (400, [auth, length, ('Transfer-Encoding', 'chunked')], payload),
                (400, [auth, length, ('X', 'x\r\n Transfer-Encoding: chunked')], payload),
                (400, [auth, ('Content-Length', '+' + size)], payload),
                (413, [auth, ('Content-Length', str(16 << 20))], b''),
                (400, [auth, ('Content-Length', str(len(duplicate)))], duplicate),
            ):
                with closing(_connect(url)) as client:
                    client.putrequest('POST', _CHAT)
                    client.putheader('Content-Type', 'application/json')
                    for field in fields:
                        client.putheader(*field)
                    client.endheaders(body)
                    self.assertEqual(client.getresponse().status, code)
        self.assertTrue(self.server.requests.empty())

    def test_stream_before_completion_and_parallel_request(self):
        tool = {'type': 'function', 'function': {'name': 'read', 'parameters': {'type': 'object'}}}
        payload = _BODY | {'stream': True, 'tools': [tool]}
        with bridge(self.path) as (url, key):
            with _post(url, key, payload, Cookie='private') as stream:
                self.assertEqual(stream.headers.get_content_type(), 'text/event-stream')
                self.assertEqual(stream.read(len(_EVENT)), _EVENT)
                route, headers, data = self.server.requests.get(timeout=2)
                self.assertEqual((route, data), (_CHAT, payload))
                self.assertIsNone(headers.get('Authorization'))
                self.assertIsNone(headers.get('Cookie'))
                with _post(url, key) as response:
                    self.assertEqual(response.read(), b'{}')
                self.server.finish.set()
                self.assertEqual(stream.read(), b'data: [DONE]\n\n')

    def test_no_redirect_or_successful_truncation(self):
        with bridge(self.path) as (url, key):
            with _post(url, key, _prompt('redirect')) as response:
                self.assertEqual(response.status, 502)
                self.assertIsNone(response.getheader('Location'))
            with _post(url, key, _prompt('short')) as response:
                with self.assertRaises(IncompleteRead):
                    response.read()

    def test_shutdown_and_client_abort_cancel_silent_inference(self):
        for abort in (True, False):
            self.server.cancelled.clear()
            with bridge(self.path) as (url, key):
                client = self.enterContext(closing(_connect(url)))
                client.request('POST', _CHAT, json.dumps(_prompt('silent')),
                               {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'})
                self.server.requests.get(timeout=2)
                if abort:
                    client.close()
                    self.assertTrue(self.server.cancelled.wait(2))
            self.assertTrue(self.server.cancelled.wait(2))
