"""Portable checks on the real HTTP listener and strict native frame reader."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest

import native_canary as nc


class WireTests(unittest.TestCase):
    def test_terminal_is_consistent_with_tokens_already_emitted(self):
        for frame in ({'id': True}, {'id': 248046}, {'id': -1}, {'id': nc.VOCAB},
                      {'finish': 'length', 'stop_id': None}, {'finish': 'stop', 'stop_id': None},
                      {'finish': 'stop', 'stop_id': 3}, {'finish': 'cancelled', 'stop_id': None}):
            with self.subTest(frame=frame), self.assertRaises(nc.WireError):
                nc._token(frame, 1, 2, draining=False)
        for frame in ({'id': 17}, {'finish': 'stop', 'stop_id': 248046}):
            with self.assertRaises(nc.WireError):
                nc._token(frame, 2, 2, draining=True)
        self.assertFalse(nc._token(dict(finish='cancelled', stop_id=None), 0, 2, draining=True))
        self.assertFalse(nc._token(dict(finish='length', stop_id=None), 2, 2, draining=False))
        self.assertFalse(nc._token(dict(finish='stop', stop_id=248046), 1, 2, draining=False))

    def test_key_cannot_be_shared_redirected_or_multi_line(self):
        with tempfile.TemporaryDirectory() as d:
            key = Path(d)/'key'
            key.write_bytes(b'one\ntwo')
            key.chmod(0o600)
            with self.assertRaises(ValueError):
                nc.read_key(key)
            key.write_bytes(b'private\n')
            self.assertEqual(nc.read_key(key), b'private')
            link = Path(d)/'link'
            link.symlink_to(key)
            with self.assertRaises(OSError):
                nc.read_key(link)
            key.chmod(0o640)
            with self.assertRaises(ValueError):
                nc.read_key(key)


class ListenerTests(unittest.TestCase):
    def setUp(self):
        # No worker or tokenizer is needed for these pre-inference responses.
        self.server = nc.serve(None, None, b'local-test')
        self.thread = threading.Thread(target=self.server.serve_forever, args=(.02,))
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def issue(self, method, path, body=None, bearer=('local-test',)):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        try:
            conn.putrequest(method, path)
            for key in bearer:
                conn.putheader('Authorization', 'Bearer ' + key)
            if body is not None:
                conn.putheader('Content-Length', str(len(body)))
            conn.endheaders(body)
            response = conn.getresponse()
            self.assertTrue(response.will_close)
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_auth_and_busy_before_tokenization(self):
        for bearer in ((), ('unrecognized',), ('local-test', 'local-test')):
            self.assertEqual(self.issue('GET', '/v1/models', bearer=bearer)[0], 401)
        status, inventory = self.issue('GET', '/v1/models')
        self.assertEqual((status, [m['id'] for m in inventory['data']]), (200, ['native-canary']))
        path = '/v1/chat/completions'
        self.assertEqual(self.issue('POST', path, b'{')[0], 400)
        self.assertEqual(self.issue('POST', path, b'{"messages":[],"messages":[]}')[0], 400)
        with self.server.active:
            self.assertEqual(self.issue('POST', path, b'{}')[0], 429)
            self.assertEqual(self.issue('POST', path, b'{}', bearer=())[0], 401)
        self.assertEqual(self.issue('POST', '/switch', b'{}')[0], 404)

    def test_public_and_reserved_listeners_refused(self):
        for host, port in [('0.0.0.0', 0), ('localhost', 0), ('127.0.0.1', 8080),
                           ('127.0.0.1', 8090), ('127.0.0.1', 18080)]:
            with self.assertRaises(ValueError):
                nc.serve(None, None, b'key', host, port)


if __name__ == '__main__':
    unittest.main()
