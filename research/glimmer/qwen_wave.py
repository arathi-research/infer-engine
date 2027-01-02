"""Run the serial OMP control against an already-loaded private Strata trial."""

from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException
import json
import math
import secrets
from threading import Event, Lock, Thread
from time import monotonic

import bridge
from omp_wave import run_wave


_ALIAS = 'qwen4-strata-256k'


def _budget(mon, requested):
    if getattr(mon, 'aborted', False):
        raise RuntimeError('private trial cancelled')
    if hasattr(mon, 'budget'):  # Campaign monitors include check() in budget().
        return min(requested, mon.budget())
    mon.check()
    return requested


class _Handler(bridge._Handler):
    def _forward(self, body):
        chat = json.loads(body)
        if (not chat['messages'] or type(chat.get('stream', False)) is not bool
                or any(m.get('role') not in ('system', 'user', 'assistant', 'tool') for m in chat['messages'])):
            return self.send_error(400)
        chat['model'] = self.server.host.MODEL
        try:
            payload = json.dumps(chat, allow_nan=False, separators=(',', ':')).encode()
        except (ValueError, RecursionError):
            return self.send_error(400)
        try:
            with self.server.lane, self.server.connection(self.connection) as conn:
                conn.request('POST', bridge._CHAT, payload, {
                    'Content-Type': 'application/json', 'Authorization': 'Bearer ' + self.server.key,
                    'Connection': 'close'})
                with conn.getresponse() as response:
                    mime = 'text/event-stream' if chat.get('stream') else 'application/json'
                    if response.status != 200 or response.headers.get_content_type() != mime:
                        return self.send_error(502)
                    self._relay(response)  # Forward native SSE deltas without buffering or rewriting them.
        except (HTTPException, OSError):
            if not self.started:
                self.send_error(502)


class _Server(bridge._Server):
    def __init__(self, h, mon, key, token, deadline):
        super().__init__(None, token, _ALIAS)
        self.RequestHandlerClass = _Handler
        self.host, self.mon, self.key, self.deadline = h, mon, key, deadline
        self.lane = Lock()
        self.failed = Event()

    def handle_error(self, request, client_address):
        # socketserver's default traceback can include upstream response data.
        self.failed.set()

    def service_actions(self):
        super().service_actions()
        try:
            self.mon.check()
        except Exception:
            # Monitor exceptions belong to the owning trial, not to an OMP client.
            self.failed.set()
        if self.failed.is_set() or monotonic() >= self.deadline:
            # Even a continually trickling stream must stop at the wall deadline.
            with self.lock:
                self.stopping = True
                for client, upstream in self.live.values():
                    bridge._interrupt(client)
                    if upstream is not None:
                        bridge._interrupt(upstream)

    @contextmanager
    def connection(self, client):
        mon = self.mon
        current = getattr(mon, 'current', None)  # Campaign Monitor.abort() interrupts this registry.
        with closing(HTTPConnection('127.0.0.1', 8080, timeout=5)) as conn:
            with mon.lock:
                if self.stopping or self.failed.is_set() or monotonic() >= self.deadline:
                    raise ConnectionAbortedError
                if mon.port is not None:
                    raise RuntimeError('private slot already owned')
                try:
                    mon.check()
                    self.host.clients()
                    remaining = _budget(mon, self.deadline - monotonic())
                except OSError:
                    # Do not mistake a failed ownership check for a transport error.
                    raise RuntimeError('private client inventory unavailable') from None
                if remaining <= 0 or self.stopping:
                    raise ConnectionAbortedError
                conn.timeout = min(5, remaining)
                conn.connect()
                port = conn.sock.getsockname()[1]
                # getresponse() can detach the socket. Keep a cancellable handle
                # through the final read and release it under the monitor lock.
                cancel = conn.sock.dup()
                mon.port = port
                if current is not None:
                    current[port] = cancel
            try:
                conn.sock.settimeout(remaining)
                self.watch(client, cancel)
                yield conn
            finally:
                with mon.lock:
                    try:
                        cancel.close()
                        conn.close()
                    finally:
                        if current is not None:
                            del current[port]
                        mon.port = None


@contextmanager
def _adapter(h, mon, key, deadline):
    if mon.live or not mon.owner:
        raise ValueError('expected an owned private trial')
    token = secrets.token_urlsafe(32)
    with _Server(h, mon, key, token, deadline) as server:
        thread = Thread(target=server.serve_forever, args=(0.05,))
        thread.start()
        try:
            yield f'http://127.0.0.1:{server.server_address[1]}/v1', token
        finally:
            server.shutdown()
            thread.join()
    if server.failed.is_set():
        raise RuntimeError('private control guard failed')


def run_control(h, mon, key, work, *, timeout=360) -> dict:
    """Use exactly the Glimmer read-only tasks and blind handoff, one client at a time."""
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('expected a finite positive timeout')
    try:
        deadline = monotonic() + _budget(mon, timeout)
        with _adapter(h, mon, key, deadline) as (url, token):
            result = run_wave(url, _ALIAS, token, work, clients=1, timeout=deadline - monotonic())
        _budget(mon, timeout)
        return result
    except Exception:
        # Never publish an upstream exception, subprocess argv or event payload.
        raise RuntimeError('private OMP control failed') from None
