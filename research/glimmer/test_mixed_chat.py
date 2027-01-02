import io
from http.client import HTTPResponse
import json
from types import SimpleNamespace
import unittest

from mixed_chat import Reply, code_ok, coding, consume, overlap


def _stream(model, events, *, finish='stop', cached=7):
    chunks = [dict(reasoning_content='checking'), *[dict(content=part) for part in events]]
    rows = [dict(model=model, choices=[dict(index=0, delta=delta, finish_reason=None)]) for delta in chunks]
    rows += [dict(model=model, choices=[dict(index=0, delta={}, finish_reason=finish)]),
             dict(model=model, choices=[], usage=dict(prompt_tokens=8, completion_tokens=len(chunks),
                  total_tokens=8 + len(chunks), prompt_tokens_details=dict(cached_tokens=cached)))]
    wire = b'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\n\r\n: ping\n'
    wire += b''.join(b'data: ' + json.dumps(row).encode() + b'\n\n' for row in rows) + b'data: [DONE]\n\n'
    response = HTTPResponse(SimpleNamespace(makefile=lambda *_: io.BytesIO(wire)))
    response.begin()
    return response


class Mixed(unittest.TestCase):
    def test_overlap_requires_advancing_streams_not_waiting_an_open_socket(self):
        def stream(*events):
            return Reply({}, list(events), 0, 10, {})
        quick = stream(1, 2, 3, 4, 5)
        self.assertFalse(overlap([quick, stream(6, 7, 8)])['concurrent'])
        self.assertFalse(overlap([quick, stream(.5, 6)])['concurrent'])
        self.assertTrue(overlap([quick, stream(1.5, 2.5, 3.5, 4.5)])['concurrent'])

    def test_exact_module_and_stream_accounting(self):
        _, expected = coding('g', 0)
        with _stream('g', ['```python\n', expected, '\n```']) as s:
            reply = consume(s, 1, 'g', clock=iter((2, 3, 4, 5, 6)).__next__)
        self.assertTrue(code_ok(reply, expected))
        self.assertEqual((reply.summary['cached_tokens'], reply.summary['first_s'], reply.summary['answer_s']),
                         (7, 1, 2))
        self.assertNotIn(expected, json.dumps(reply.summary))
        reply.message['content'] = expected + '\nprint(0)'
        self.assertFalse(code_ok(reply, expected))
        with _stream('g', [expected], finish='length') as s:
            self.assertFalse(code_ok(consume(s, 0, 'g'), expected))

    def test_wrong_model_or_impossible_reuse(self):
        for model, cached in [('q', 2), ('g', 10)]:
            with _stream(model, ['42'], cached=cached) as s, self.assertRaises(ValueError):
                consume(s, 0, 'g')
