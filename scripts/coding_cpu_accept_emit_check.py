"""Offline backend accept-hook checks; never connect to the deployed ports."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import struct
import tempfile
import time
from unittest.mock import patch

import coding_cpu_accept_emit as hook


def self_check():
    assert hook._SINK == f'/run/user/{os.getuid()}/iq3-bench-accept.sock' and hook._PORT == 8080
    invocation = 'e' * 32
    with ExitStack() as stack:
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        sink = directory / 'accept.sock'
        listener = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
        listener.bind(('127.0.0.1', 0))
        listener.listen()
        addr = listener.getsockname()

        def pair(bind_ip='127.0.0.1'):
            client = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
            client.bind((bind_ip, 0))
            client.connect(addr)
            return client, stack.enter_context(listener.accept()[0])

        client, server = pair()

        def emit(sock=server, path=sink):
            hook._emit_accepted(sock, str(path), addr[1])

        with patch.object(hook, '_leg', side_effect=AssertionError('inspected socket without observer')):
            emit()
        rx = stack.enter_context(socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK))
        rx.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
        rx.bind(str(sink))
        sink.chmod(0o600)
        stack.enter_context(patch.dict(os.environ, INVOCATION_ID=invocation))

        def empty():
            try:
                rx.recv(1024)
            except BlockingIOError:
                return
            raise AssertionError('unexpected accept receipt')

        lo = time.monotonic_ns()
        emit()
        hi = time.monotonic_ns()
        raw, ancillary, flags, _ = rx.recvmsg(1024, socket.CMSG_SPACE(12))
        assert not flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC)
        (level, kind, credentials), = ancillary
        assert (level, kind) == (socket.SOL_SOCKET, socket.SCM_CREDENTIALS)
        assert struct.unpack('=iii', credentials) == (os.getpid(), os.getuid(), os.getgid())
        receipt = json.loads(raw)
        at = receipt.pop('at_ns')
        cookie, = struct.unpack('=Q', server.getsockopt(socket.SOL_SOCKET, 57, 8))
        fd = server.fileno()
        inode = os.fstat(fd).st_ino
        assert os.readlink(f'/proc/self/fd/{fd}') == f'socket:[{inode}]' and inode and cookie
        assert type(at) is int and lo <= at <= hi
        assert receipt == dict(version=1, invocation=invocation,
                               leg=[addr[1], client.getsockname()[1], fd, inode, cookie])
        empty()

        emit(client)  # Outgoing leg.
        emit(listener)
        emit(rx)
        emit(pair('127.0.0.2')[1])  # No other loopback literal permitted.
        with patch.dict(os.environ, INVOCATION_ID='unverified'):
            emit()
        alias = directory / 'alias'
        alias.symlink_to(sink)
        emit(path=alias)
        sink.chmod(0o660)
        emit()
        sink.chmod(0o600)
        empty()

        sends = []

        def full(sender, *args):
            sends.append(sender)
            assert sender.gettimeout() == 0
            raise BlockingIOError

        with patch.object(socket.socket, 'sendto', full):
            emit()
        assert len(sends) == 1 and sends[0].fileno() == -1
        client.sendall(b'x')
        assert server.recv(1) == b'x'  # The serving socket still belongs to the caller.

        # Isolate each identity field: a changed FD (even a dup of the same
        # socket), inode, or cookie must independently suppress publication.
        dup = stack.enter_context(server.dup())
        for field in (2, 3, 4):
            values = iter((False, True))
            read_leg = hook._leg

            def changed(sock, port):
                leg = list(read_leg(sock, port))
                if next(values):
                    leg[field] = dup.fileno() if field == 2 else leg[field] + 1
                return tuple(leg)

            with patch.object(hook, '_leg', changed):
                emit()
            empty()

        # Replace the accepted FD between the two identity reads. Even though its
        # number and local port stay the same, the new leg must not be attested.
        _, other = pair()

        def replace():
            os.dup2(other.fileno(), fd)
            return lo

        with patch.object(hook.time, 'monotonic_ns', replace):
            emit()
        assert server.fileno() == fd and os.fstat(fd).st_ino != inode
        assert struct.unpack('=Q', server.getsockopt(socket.SOL_SOCKET, 57, 8))[0] != cookie
        empty()
