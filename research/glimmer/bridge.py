"""One temporary loopback Chat Completions endpoint for the local OMP wave."""

from contextlib import closing, contextmanager, suppress
from http.client import HTTPException
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import secrets
import select
import socket
import stat
from socketserver import ThreadingTCPServer
from threading import Lock, Thread

from runtime import _UnixHTTP


_CHAT = '/v1/chat/completions'
_REQUEST_LINE = f'POST {_CHAT} HTTP/1.1\r\n'.encode()
_LIMIT = 2 * 1024 * 1024


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError('duplicate JSON key')
    return obj


def _function(call):
    return (isinstance(call, dict) and call.get('type') == 'function'
            and isinstance(call.get('function'), dict))


def _native(calls):
    return calls is None or (isinstance(calls, list) and all(map(_function, calls)))


def _allowed(body, target):
    try:
        data = json.loads(body.decode('utf-8'), object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return False
    if not isinstance(data, dict) or data.get('model') != target:
        return False
    if not _native(data.get('tools')) or {'functions', 'function_call', 'web_search_options'} & data.keys():
        return False
    choice = data.get('tool_choice')
    if choice not in (None, 'none', 'auto', 'required') and not _function(choice):
        return False
    messages = data.get('messages')
    if not isinstance(messages, list):
        return False
    for message in messages:
        if (not isinstance(message, dict) or 'function_call' in message
                or not _native(message.get('tool_calls'))):
            return False
        content = message.get('content')
        if content is None or isinstance(content, str):
            continue
        # No URL-bearing image, file or audio parts on this text-only route.
        if not isinstance(content, list) or not all(
                isinstance(part, dict) and part.get('type') == 'text'
                and isinstance(part.get('text'), str) for part in content):
            return False
    return True


class _Handler(BaseHTTPRequestHandler):
    timeout = 5
    protocol_version = 'HTTP/1.1'
    disable_nagle_algorithm = True
    started = False

    def log_message(self, *args):
        # Never log a request line, credential or inference payload.
        pass

    def send_error(self, code, message=None, explain=None):
        self.send_response_only(code)
        self.send_header('Content-Length', '0')
        self.send_header('Connection', 'close')
        self.end_headers()

    def handle_expect_100(self):
        self.send_error(417)
        return False

    def handle(self):
        # One request per connection. Never interpret trailing bytes as another request.
        with suppress(OSError):
            self.handle_one_request()

    def do_POST(self):
        if self.raw_requestline != _REQUEST_LINE:
            return self.send_error(404)
        headers = self.headers
        auth = headers.get_all('Authorization', [])
        if len(auth) != 1 or not secrets.compare_digest(auth[0].encode('latin1'), self.server.bearer):
            return self.send_error(401)
        lengths = headers.get_all('Content-Length', [])
        if (headers.defects or 'Transfer-Encoding' in headers or 'Content-Encoding' in headers
                or 'Expect' in headers or len(lengths) != 1
                or not lengths[0].isascii() or not lengths[0].isdigit()
                or any('\r' in v or '\n' in v for _, v in headers.raw_items())):
            return self.send_error(400)
        if len(lengths[0]) > len(str(_LIMIT)):
            return self.send_error(413)
        length = int(lengths[0])
        if length > _LIMIT:
            return self.send_error(413)
        if len(headers.get_all('Content-Type', [])) != 1 or headers.get_content_type() != 'application/json':
            return self.send_error(415)
        body = self.rfile.read(length)
        if len(body) != length or not _allowed(body, self.server.target):
            return self.send_error(400)
        self._forward(body)

    def _forward(self, body):
        # Rebuild the request, never passing through authorization, proxy or routing headers.
        with closing(_UnixHTTP(self.server.path, 5, self.server.peer)) as conn:
            try:
                conn.request('POST', _CHAT, body, {'Content-Type': 'application/json', 'Connection': 'close'})
                conn.sock.settimeout(90)  # CPU prefill; idle timeout, not a limit on the full stream.
                # getresponse() can detach the socket from conn on Connection: close.
                with conn.sock.dup() as cancel:
                    self.server.watch(self.connection, cancel)
                    with conn.getresponse() as response:
                        self._relay(response)
            except (HTTPException, OSError, RuntimeError):
                if not self.started:
                    self.send_error(502)

    def _relay(self, response):
        if not 200 <= response.status < 600 or 300 <= response.status < 400:
            return self.send_error(502)
        self.started = True
        self.send_response_only(response.status)
        self.send_header('Content-Type', response.headers.get_content_type())
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()
        # read1 returns after one underlying read, even for close-delimited SSE.
        while block := response.read1(65536):
            self.wfile.write(b'%x\r\n' % len(block))
            self.wfile.write(block)
            self.wfile.write(b'\r\n')
        if not response.length:  # Never mark a truncated fixed-length response complete.
            self.wfile.write(b'0\r\n\r\n')


def _interrupt(sock):
    with suppress(OSError):
        sock.shutdown(socket.SHUT_RDWR)


class _Server(ThreadingTCPServer):
    def __init__(self, path, key, target, peer=None):
        self.path = path
        self.peer = peer
        self.target = target
        self.bearer = f'Bearer {key}'.encode()
        self.lock = Lock()
        self.live = {}
        self.poller = select.poll()
        self.stopping = False
        super().__init__(('127.0.0.1', 0), _Handler)

    def process_request(self, request, address):
        with self.lock:
            self.live[request.fileno()] = (request, None)
        super().process_request(request, address)

    def watch(self, client, upstream):
        # Once the body is complete, a disconnect must cancel even a silent prefill.
        with self.lock:
            if self.stopping:
                raise ConnectionAbortedError
            self.live[client.fileno()] = (client, upstream)
            self.poller.register(client, select.POLLIN)

    def service_actions(self):
        with self.lock:
            for fd, _ in self.poller.poll(0):
                _interrupt(self.live[fd][1])

    def shutdown_request(self, request):
        with self.lock:
            _, upstream = self.live.pop(request.fileno())
            if upstream is not None:
                self.poller.unregister(request)
        super().shutdown_request(request)

    def server_close(self):
        with self.lock:
            self.stopping = True
            for client, upstream in self.live.values():
                _interrupt(client)
                if upstream is not None:
                    _interrupt(upstream)
        super().server_close()  # Join non-daemon handlers after interrupting their reads.


@contextmanager
def bridge(sock: Path, *, target='glimmer', peer=None):
    if type(target) is not str or target not in ('glimmer', 'qwen4-iq4-xs'):
        raise ValueError('unsupported local model alias')
    path = sock.absolute()
    parent, endpoint = path.parent.lstat(), path.lstat()
    if (path.suffix != '.sock' or not stat.S_ISSOCK(endpoint.st_mode)
            or not stat.S_ISDIR(parent.st_mode) or parent.st_mode & 0o077
            or parent.st_uid != os.geteuid() or endpoint.st_uid != os.geteuid()):
        raise ValueError('expected an owned Unix .sock in a private directory')
    key = secrets.token_urlsafe(32)
    with _Server(path, key, target, peer) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_address[1]}/v1', key
        finally:
            server.shutdown()
            thread.join()
