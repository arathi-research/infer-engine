"""Offline IQ3 picker evidence fixtures. Only ephemeral loopback ports and a private datagram path."""
from contextlib import ExitStack, nullcontext
import importlib.util
import json
import os
from pathlib import Path
import socket
import struct
import tempfile
import time
from unittest.mock import patch


def _listener(stack):
    sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
    sock.bind(('127.0.0.1', 0))
    sock.listen()
    return sock


def _pair(stack, listener):
    client = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
    client.connect(listener.getsockname())
    server = stack.enter_context(listener.accept()[0])
    return client, server


def _identity(sock):
    cookie, = struct.unpack('=Q', sock.getsockopt(socket.SOL_SOCKET, 57, 8))
    inode = os.fstat(sock.fileno()).st_ino
    assert inode and cookie
    return [sock.getsockname()[1], sock.getpeername()[1], sock.fileno(), inode, cookie]


def _empty(rx):
    try:
        rx.recv(2048)
    except BlockingIOError:
        return
    raise AssertionError('unexpected picker evidence')


def emitter_self_check():
    spec = importlib.util.spec_from_file_location('iq3_fixture_router', Path(__file__).with_name('context-router.py'))
    router = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(router)
    generation, invocation = 'a' * 32, 'b' * 32
    assert router._IQ3_EVIDENCE_SOCKET == f'/run/user/{os.getuid()}/iq3-bench-evidence.sock'
    assert (router._IQ3_EVIDENCE_BACKEND_PORT, router._IQ3_EVIDENCE_PICKER_PORT) == (8080, 8090)
    with ExitStack() as stack:
        sink = Path(stack.enter_context(tempfile.TemporaryDirectory())) / 'evidence.sock'
        rx = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK))
        rx.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
        rx.bind(str(sink)); sink.chmod(0o600)
        picker, backend = _listener(stack), _listener(stack)
        _, down = _pair(stack, picker)
        stack.enter_context(patch.multiple(router, _IQ3_EVIDENCE_SOCKET=str(sink),
                                           _IQ3_EVIDENCE_PICKER_PORT=picker.getsockname()[1],
                                           _IQ3_EVIDENCE_BACKEND_PORT=backend.getsockname()[1],
                                           UPSTREAM=f'http://127.0.0.1:{backend.getsockname()[1]}',
                                           shared_handoff_lease=nullcontext, require_iq3_selection=lambda: generation))
        stack.enter_context(patch.dict(os.environ, INVOCATION_ID=invocation))

        # Feed real HTTPConnection two preconnected TCP sockets with ready responses. No
        # background server, systemd invocation, inference, or timing-dependent accepts.
        data_sock, data_peer = _pair(stack, backend)
        meta_sock, meta_peer = _pair(stack, backend)
        expected_up = [_identity(data_sock), _identity(meta_sock)]
        restored = iter([data_sock, meta_sock])
        def connect(connection):
            connection.sock = next(restored)
        for peer, body in ((meta_peer, json.dumps({'data': [{'id': router.IQ3_MODEL}]}).encode()),
                           (data_peer, b'fixture-answer')):
            peer.sendall(b'HTTP/1.0 200 OK\r\nContent-Length: ' + str(len(body)).encode() + b'\r\n\r\n' + body)
        lo = time.monotonic_ns()
        with patch.object(router.http.client.HTTPConnection, 'connect', connect):
            with router.selected_model_response({'model': router.IQ3_ALIAS, 'prompt': 'private'},
                                                '/v1/chat/completions', {'Authorization': 'Bearer private'},
                                                downstream=down) as (status, _, response):
                assert status == 200 and response.read() == b'fixture-answer'
        hi = time.monotonic_ns()
        for identity in expected_up:
            body, ancillary, flags, _ = rx.recvmsg(2048, socket.CMSG_SPACE(12))
            assert not flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC)
            (level, kind, credentials), = ancillary
            assert (level, kind) == (socket.SOL_SOCKET, socket.SCM_CREDENTIALS)
            assert struct.unpack('=iii', credentials) == (os.getpid(), os.getuid(), os.getgid())
            record = json.loads(body)
            at = record.pop('at_ns')
            assert type(at) is int and lo <= at <= hi
            assert record == dict(version=1, invocation=invocation, generation=generation,
                                  up=identity, down=_identity(down))
        _empty(rx)

        upstream, _ = _pair(stack, backend)
        def emit():
            router._emit_iq3_evidence(upstream, down, generation)
        cancellation = router.RequestCancellation(down, ())
        cancellation.connected(upstream)  # Non-IQ3 connection, even with an active observer.
        router._emit_iq3_evidence(down, upstream, generation)  # Wrong directions/ports.
        router._emit_iq3_evidence(upstream, rx, generation)  # Not an accepted TCP connection.
        router._emit_iq3_evidence(upstream, down, 'not-an-invocation')
        with patch.dict(os.environ, INVOCATION_ID=''):
            emit()
        sink.chmod(0o606)
        emit()
        sink.chmod(0o600)
        alias = sink.with_name('alias'); alias.symlink_to(sink)
        with patch.object(router, '_IQ3_EVIDENCE_SOCKET', str(alias)):
            emit()
        with patch.object(router, '_IQ3_EVIDENCE_SOCKET', str(sink.with_name('absent'))):
            emit()
        peername = socket.socket.getpeername
        with patch.object(socket.socket, 'getpeername', lambda s: ('192.0.2.9', peername(s)[1])
                          if s is down else peername(s)):
            emit()
        _empty(rx)

        # A full observer queue must not fail dispatch, block, retry, or leak its sender FD.
        attempts = []
        def full(sender, payload):
            assert sender.gettimeout() == 0 and cancellation.lock.locked()
            attempts.append(sender)
            raise BlockingIOError
        with patch.object(socket.socket, 'send', full):
            cancellation.connected(upstream, iq3_generation=generation)
        assert len(attempts) == 1 and attempts[0].fileno() == -1

        # Force FD reuse exactly at the recorded instant; the trailing identity check
        # must suppress the datagram even though both sockets are valid outbound TCP.
        replacement, _ = _pair(stack, backend)
        def reuse_fd():
            os.dup2(replacement.fileno(), upstream.fileno())
            return lo
        with patch.object(router.time, 'monotonic_ns', reuse_fd):
            emit()
        _empty(rx)

        # Cancellation can precede publication of a successfully connected socket.
        cancelled = router.RequestCancellation(down, ())
        cancelled._cancel()
        try:
            cancelled.connected(replacement, iq3_generation=generation)
        except router.DownstreamDisconnected:
            pass
        else:
            raise AssertionError('cancellation was ignored')
        assert replacement.fileno() == -1
        _empty(rx)
