#!/usr/bin/env python3
"""Local-only, opt-in native chat canary. No service or picker integration."""
import argparse
import codecs
import hmac
import ipaddress
import json
import os
import select
import signal
import socket
import stat
import subprocess
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from native_chat import CONTEXT, MAX_BODY, VOCAB, load_sdk, strict_json

MODEL = 'native-canary'
RESERVED_PORTS = {8080, 8090, 18080}


def _json(data):
    return json.dumps(data, ensure_ascii=True, separators=(',', ':'), allow_nan=False).encode('ascii')


def _token(frame, count, limit, *, draining):
    """Check all terminal fields, including tokens buffered during cancellation."""
    if frame.keys() == {'id'}:
        i = frame['id']
        if type(i) is int and 0 <= i < VOCAB and i not in (248044, 248046) and count < limit:
            return True
    elif frame.keys() == {'finish', 'stop_id'}:
        reason, stop = frame['finish'], frame['stop_id']
        if ((reason == 'stop' and type(stop) is int and stop in (248044, 248046) and count < limit)
                or (reason == 'length' and count == limit and stop is None)
                or (reason == 'cancelled' and draining and stop is None)):
            return False
    raise WireError('invalid child frame')


class WireError(Exception):
    pass


class Disconnected(Exception):
    pass


class StopRequested(Exception):
    pass


class NativeWorker:
    """One exclusive, already spawned child; any wire failure permanently closes it."""
    def __init__(self, process, startup_timeout=30, request_timeout=300, drain_timeout=10):
        self.process = process
        self.request_timeout = request_timeout
        self.drain_timeout = drain_timeout
        self.lock = threading.Lock()
        self.buffer = bytearray()
        self.closed = False
        try:
            frame = self._frame(time.monotonic() + startup_timeout, None)
            if frame != {'ready': True, 'context': CONTEXT} or frame.get('ready') is not True or type(frame.get('context')) is not int:
                raise WireError('invalid startup frame')
        except BaseException:
            self.close()
            raise

    @classmethod
    def launch(cls, executable, pack, native, ple_gguf, **kwargs):
        process = subprocess.Popen([str(executable), '--pack', str(pack), '--native', str(native),
                                    '--ple-gguf', str(ple_gguf)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.DEVNULL, bufsize=0, close_fds=True)
        return cls(process, **kwargs)

    def close(self):
        if self.closed:
            return
        self.closed = True
        p = self.process
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        for f in (p.stdin, p.stdout):
            if f:
                f.close()

    @staticmethod
    def _disconnected(sock):
        if sock is None:
            return False
        try:
            # This server closes after each response; EOF or pipelined input cancels it.
            sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            return True
        except (BlockingIOError, InterruptedError):
            return False
        except OSError:
            return True

    def _frame(self, deadline, sock):
        fd = self.process.stdout.fileno()
        while True:
            if time.monotonic() >= deadline:
                raise TimeoutError('child deadline exceeded')
            at = self.buffer.find(b'\n')
            if at >= 0:
                if at > 4096:
                    raise WireError('oversize child frame')
                line = bytes(self.buffer[:at]); del self.buffer[:at + 1]
                try:
                    obj = strict_json(line.decode('ascii'))
                except (ValueError, UnicodeError, RecursionError):
                    raise WireError('invalid child frame') from None
                if not isinstance(obj, dict):
                    raise WireError('invalid child frame')
                return obj
            if len(self.buffer) > 4096:
                raise WireError('oversize child frame')
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('child deadline exceeded')
            readable, _, _ = select.select([fd] + ([sock] if sock else []), [], [], remaining)
            if sock in readable and self._disconnected(sock):
                raise Disconnected()
            if fd in readable:
                part = os.read(fd, 4096)
                if not part:
                    raise WireError('child closed output')
                self.buffer.extend(part)

    def _submit(self, payload, sock, deadline):
        fd = self.process.stdin.fileno()
        os.set_blocking(fd, False)
        view = memoryview(payload)
        while view:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('submission deadline exceeded')
            r, w, _ = select.select([sock] if sock else [], [fd], [], remaining)
            if sock in r and self._disconnected(sock):
                raise Disconnected()
            if fd in w:
                try:
                    n = os.write(fd, view)
                except BrokenPipeError:
                    raise WireError('child closed input') from None
                view = view[n:]

    def generate(self, ids, max_tokens, sock=None, on_token=None):
        if self.closed:
            raise WireError('worker unavailable')
        if (not isinstance(ids, list) or not ids or type(max_tokens) is not int or
                not 1 <= max_tokens <= 8192 or len(ids) + max_tokens > CONTEXT or
                any(type(i) is not int or not 0 <= i < VOCAB for i in ids)):
            raise ValueError('invalid native request')
        payload = _json({'ids': ids, 'max_tokens': max_tokens}) + b'\n'
        if len(payload) > MAX_BODY:
            raise ValueError('native request too large')
        if not self.lock.acquire(blocking=False):
            raise BlockingIOError('worker busy')
        submitted = False
        count = 0
        try:
            if self.closed:
                raise WireError('worker unavailable')
            if self.buffer or select.select([self.process.stdout.fileno()], [], [], 0)[0]:
                raise WireError('unexpected trailing child output')
            deadline = time.monotonic() + self.request_timeout
            self._submit(payload, sock, deadline)
            submitted = True
            while True:
                frame = self._frame(deadline, sock)
                if not _token(frame, count, max_tokens, draining=False):
                    return frame, count
                count += 1
                if on_token:
                    on_token(frame['id'])
        except (Disconnected, BrokenPipeError, ConnectionResetError, TimeoutError, StopRequested) as exc:
            acknowledged = False
            drained = False
            terminal = None
            if submitted and self.process.poll() is None:
                try:
                    self.process.send_signal(signal.SIGUSR1)
                    deadline = time.monotonic() + self.drain_timeout
                    while True:
                        frame = self._frame(deadline, None)
                        if not _token(frame, count, max_tokens, draining=True):
                            acknowledged = frame['finish'] == 'cancelled'
                            terminal = frame
                            drained = True
                            break
                        count += 1
                except (OSError, TimeoutError, WireError):
                    pass
            if not acknowledged:
                self.close()
            if isinstance(exc, StopRequested):
                if drained:
                    return {'finish': 'stop', 'stop_id': terminal['stop_id']}, count
                raise WireError('stop drain failed') from None
            raise
        except BaseException:
            self.close()
            raise
        finally:
            self.lock.release()


class CanaryServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, address, worker, chat, key):
        self.worker, self.chat, self.key = worker, chat, key
        self.active = threading.Lock()
        super().__init__(address, Handler)

    def handle_error(self, request, client_address):
        # Tracebacks can include untrusted request data.
        pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 15

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(self.timeout)
        self.header_timer = threading.Timer(self.timeout, self._expire_input)
        self.header_timer.daemon = True
        self.header_timer.start()

    def _expire_input(self):
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def finish(self):
        self.header_timer.cancel()
        super().finish()

    def reply(self, status, value):
        data = _json(value)
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def authorized(self):
        values = self.headers.get_all('Authorization', [])
        return len(values) == 1 and hmac.compare_digest(values[0].encode('utf-8'), b'Bearer ' + self.server.key)

    def do_GET(self):
        self.header_timer.cancel()
        if not self.authorized():
            return self.reply(401, {'error': {'message': 'unauthorized'}})
        if self.path != '/v1/models':
            return self.reply(404, {'error': {'message': 'not found'}})
        self.reply(200, {'object': 'list', 'data': [{'id': MODEL, 'object': 'model', 'owned_by': 'local'}]})

    def do_POST(self):
        if not self.authorized():
            return self.reply(401, {'error': {'message': 'unauthorized'}})
        if self.path != '/v1/chat/completions':
            return self.reply(404, {'error': {'message': 'not found'}})
        lengths = self.headers.get_all('Content-Length', [])
        if len(lengths) != 1 or len(lengths[0]) > 7 or not lengths[0].isascii() or not lengths[0].isdigit() or self.headers.get('Transfer-Encoding') is not None:
            return self.reply(400, {'error': {'message': 'invalid body length'}})
        length = int(lengths[0])
        if not 0 < length <= MAX_BODY:
            return self.reply(413, {'error': {'message': 'body too large'}})
        if not self.server.active.acquire(blocking=False):
            return self.reply(429, {'error': {'message': 'worker busy'}})
        started = False
        try:
            deadline = time.monotonic() + self.timeout
            chunks = []
            remaining = length
            while remaining:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError('body deadline exceeded')
                self.connection.settimeout(left)
                chunk = self.rfile.read1(min(remaining, 65536))
                if not chunk:
                    raise ValueError('incomplete body')
                chunks.append(chunk)
                remaining -= len(chunk)
            self.header_timer.cancel()
            self.connection.settimeout(self.timeout)
            raw = b''.join(chunks)
            req = strict_json(raw.decode('utf-8'))
            ids, limit, stops, schemas = self.server.chat.prepare(req)
            completion_id = 'chatcmpl-' + uuid.uuid4().hex
            created = int(time.time())
            stream = req.get('stream', False)
            decoder = codecs.getincrementaldecoder('utf-8')('strict')
            fragments = []
            seen = ''
            stop_hit = False
            # Unambiguous plain text can be delivered immediately. Tool syntax and stop
            # sequences are held until complete so partial/malformed calls never execute.
            live = stream and not schemas and not stops
            if stream:
                self.send_response(200)
                self.send_header('Content-Type', 'text/event-stream')
                self.send_header('Cache-Control', 'no-cache')
                self.send_header('Connection', 'close')
                self.end_headers(); started = True
                self.close_connection = True
                self.event(completion_id, created, {'role': 'assistant'}, None)
            def token(i):
                nonlocal seen, stop_hit
                text = decoder.decode(self.server.chat.tokenizer.token_bytes(i))
                fragments.append(text)
                if live and text:
                    self.event(completion_id, created, {'content': text}, None)
                if stops:
                    seen += text
                    if any(s in seen for s in stops):
                        stop_hit = True
                        raise StopRequested()
                    seen = seen[-max(map(len, stops)):]
            terminal, count = self.server.worker.generate(ids, limit, self.connection, token)
            # A token cap may bisect a multi-byte code point. Never send a partial one.
            tail = '' if stop_hit or terminal['finish'] == 'length' else decoder.decode(b'', final=True)
            fragments.append(tail)
            if live and tail:
                self.event(completion_id, created, {'content': tail}, None)
            text = ''.join(fragments)
            finish = terminal['finish']
            matches = [text.find(s) for s in stops if s in text]
            if matches:
                text = text[:min(matches)]
                finish = 'stop'
            text, calls = self.server.chat.parse(text, schemas)
            tool_calls = [{'id': 'call_' + uuid.uuid4().hex[:24], 'type': 'function',
                           'function': {'name': name, 'arguments': json.dumps(args, ensure_ascii=False, separators=(',', ':'))}}
                          for name, args in calls]
            if tool_calls:
                finish = 'tool_calls'
            usage = {'prompt_tokens': len(ids), 'completion_tokens': count, 'total_tokens': len(ids) + count}
            if stream:
                if not live and text:
                    self.event(completion_id, created, {'content': text}, None)
                if tool_calls:
                    self.event(completion_id, created, {'tool_calls': [dict(c, index=i) for i, c in enumerate(tool_calls)]}, None)
                self.event(completion_id, created, {}, finish)
                if (req.get('stream_options') or {}).get('include_usage'):
                    self.sse({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL, 'choices': [], 'usage': usage})
                self.wfile.write(b'data: [DONE]\n\n'); self.wfile.flush()
            else:
                message = {'role': 'assistant', 'content': text or (None if tool_calls else '')}
                if tool_calls:
                    message['tool_calls'] = tool_calls
                self.reply(200, {'id': completion_id, 'object': 'chat.completion', 'created': created, 'model': MODEL,
                                 'choices': [{'index': 0, 'message': message, 'finish_reason': finish}], 'usage': usage})
        except (ValueError, UnicodeError, RecursionError):
            if not started:
                self.reply(400, {'error': {'message': 'invalid or unsupported request'}})
        except (Disconnected, BrokenPipeError, ConnectionResetError, TimeoutError, socket.timeout):
            pass
        except (WireError, OSError):
            if not started:
                self.reply(503, {'error': {'message': 'native worker unavailable'}})
        finally:
            self.close_connection = True
            self.server.active.release()

    def sse(self, obj):
        self.wfile.write(b'data: ' + _json(obj) + b'\n\n'); self.wfile.flush()

    def event(self, ident, created, delta, finish):
        self.sse({'id': ident, 'object': 'chat.completion.chunk', 'created': created, 'model': MODEL,
                  'choices': [{'index': 0, 'delta': delta, 'finish_reason': finish}]})


def _check_endpoint(host, port):
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        raise ValueError('host must be a loopback IP literal') from None
    if address.version != 4 or not address.is_loopback or type(port) is not int or not 0 <= port <= 65535 or port in RESERVED_PORTS:
        raise ValueError('invalid loopback endpoint')


def serve(worker, chat, key, host='127.0.0.1', port=0):
    """Create, but do not start, a loopback server around an existing NativeWorker."""
    _check_endpoint(host, port)
    if not isinstance(key, bytes) or not key or b'\n' in key or b'\r' in key:
        raise ValueError('invalid bearer key')
    server = CanaryServer((host, port), worker, chat, key)
    if server.server_address[1] in RESERVED_PORTS:
        server.server_close()
        raise ValueError('reserved port')
    return server


def read_key(path):
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077 or st.st_size > 4096:
            raise ValueError('key file must be private and owned by this user')
        key = os.read(fd, 4097).rstrip(b'\n')
        if not key or b'\n' in key or b'\r' in key or any(c < 33 or c > 126 for c in key):
            raise ValueError('invalid bearer key')
        return key
    finally:
        os.close(fd)


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog='Requires the supplied Strata terminal SDK and its Python regex and Jinja2 dependencies.')
    p.add_argument('--sdk-terminal', required=True)
    p.add_argument('--worker', required=True)
    p.add_argument('--pack', required=True)
    p.add_argument('--native', required=True)
    p.add_argument('--ple-gguf', required=True)
    p.add_argument('--key-file', required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=0)
    p.add_argument('--request-timeout', type=int, default=300,
                   help='worker seconds per generation, including prefill (1–5400; default: 300)')
    args = p.parse_args()
    if not 1 <= args.request_timeout <= 5400:
        p.error('--request-timeout must be between 1 and 5400 seconds')
    _check_endpoint(args.host, args.port)
    key = read_key(args.key_file)
    chat = load_sdk(args.sdk_terminal, args.pack)
    worker = NativeWorker.launch(args.worker, args.pack, args.native, args.ple_gguf,
                                 request_timeout=args.request_timeout)
    try:
        server = serve(worker, chat, key, args.host, args.port)
        try:
            print('canary listening on %s:%d' % server.server_address, flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
    finally:
        worker.close()


if __name__ == '__main__':
    main()
