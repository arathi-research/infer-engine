import contextlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from explorer import render
from observe import collect, database, ingest, fetch


SECRET = 'never-copy-this'


def history(n=30):
    now = time.time()
    return {'totals': {'requests': n}, 'requests': [
        dict(id=SECRET + str(i), time=now-i, duration_s=round(.3+i*.2, 2),
             first_engine_token_s=.12, output_tokens=10+i, prompt_total=120, reused=90,
             decode_tok_s=40+i, finish='length' if i == 0 else 'stop', prompt=SECRET)
        for i in range(n)]}


class Collector(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = database(self.root)
        self.addCleanup(self.db.close)

    def test_retention_and_privacy(self):
        data = history()
        data['requests'][0]['finish'] = SECRET
        data['requests'][1]['time'] -= 86401
        for _ in range(2):
            ingest(self.db, 9999, data, 1, 50)
        self.assertEqual(self.db.execute('SELECT count(*) FROM requests').fetchone()[0], 29)
        ingest(self.db, 9999, data, 1, 3)
        self.assertEqual(self.db.execute('SELECT count(*) FROM requests').fetchone()[0], 3)
        self.assertNotIn(SECRET.encode(), (self.root/'index.sqlite').read_bytes())
        self.db.execute('INSERT INTO campaigns VALUES(?,?)', ('123', '[{"Metric":"</script><img>"}]'))
        page = render(self.db, 'http://127.0.0.1:3000/d/demo')
        self.assertNotIn(SECRET, page)
        self.assertNotIn('</script><img>', page)
        self.assertIn('demo?from=', page)
        with self.assertRaises(ValueError):
            render(self.db, 'https://localhost@external.invalid/d/id')

    def test_gap_reset_and_bad_schema(self):
        ingest(self.db, 9999, history(1), 1, 5)
        ingest(self.db, 9999, history(5), 1, 5)
        self.assertIn('possible gap', render(self.db))
        ingest(self.db, 9999, history(0), 1, 5)
        self.assertIn('possible restart', render(self.db))
        for bad in ({}, {'requests': [{}]}, {'requests': None}):
            with self.assertRaises(ValueError):
                ingest(self.db, 9999, bad, 1, 5)

    def test_http_and_failure(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path != '/metrics?requests=all' or self.headers.get('Accept') != 'application/json':
                    return self.send_error(404)
                if self.headers.get('Authorization') != 'Bearer ' + SECRET:
                    return self.send_error(401, SECRET)
                self.send_response(200)
                self.send_header('Content-Type', self.server.mime)
                self.end_headers()
                self.wfile.write(json.dumps(history(2)).encode())

        server = HTTPServer(('127.0.0.1', 0), Handler)
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, args=(.01,))
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.shutdown)
        key = self.root/'key'
        key.touch(mode=0o600)
        key.write_text(SECRET)
        port = server.server_port
        server.mime = 'text/plain'
        with self.assertRaises(ValueError):
            fetch(port, key)
        server.mime = 'application/json'
        args = SimpleNamespace(once=True, port=port, key_file=key, days=1, rows=5, picker=False)
        self.assertEqual(collect(self.db, args), 0)
        args.key_file = None
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(collect(self.db, args), 1)
            with patch('observe.fetch', side_effect=TimeoutError(SECRET)):
                self.assertEqual(collect(self.db, args), 1)
        self.assertNotIn(SECRET, output.getvalue())
        self.assertIn('stale or unsupported', render(self.db))
