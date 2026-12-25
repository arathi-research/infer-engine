"""Offline kernel TCP-destroy evidence checks. No traffic to deployed services."""
from contextlib import ExitStack, closing
from ipaddress import IPv4Address
import socket
import struct
import time
from typing import NamedTuple

from coding_cpu_destroy import DestroyEvidence


class _Row(NamedTuple):
    # The observer consumes only these fields of the guard's directed ss row.
    local: tuple
    peer: tuple
    cookie: int
    role: str = 'backend_accepted'


def _listener(stack):
    listener = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
    listener.bind(('127.0.0.1', 0))
    listener.listen()
    return listener


def _pair(stack, listener):
    client = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
    client.settimeout(2)
    client.connect(listener.getsockname())
    server = stack.enter_context(listener.accept()[0])
    server.settimeout(2)
    return client, server


def _identity(sock):
    local, port = sock.getsockname()
    peer, remote = sock.getpeername()
    cookie, = struct.unpack('=Q', sock.getsockopt(socket.SOL_SOCKET, getattr(socket, 'SO_COOKIE', 57), 8))
    assert cookie
    return _Row((IPv4Address(local), port), (IPv4Address(peer), remote), cookie)


def _reset(sock, peer):
    # Linux resets a socket closed with unread data, preserving the tuple in
    # the destroy notification. SO_LINGER(0) alone can disconnect/clear it.
    peer.sendall(b'x')
    assert sock.recv(1, socket.MSG_PEEK) == b'x'
    sock.close()


def _after_close(observer, sock, peer, row, key):
    expected = _identity(sock)
    start = time.monotonic_ns()
    _reset(sock, peer)
    while True:
        observer.drain()
        result = observer.describe(row)
        event = result[key]
        if event is not None:
            assert (event['local_port'], event['peer_port'], event['cookie']) == (
                expected.local[1], expected.peer[1], expected.cookie)
            assert start <= event['received_ns'] <= time.monotonic_ns()
            return result
        if time.monotonic_ns() - start >= 2_000_000_000:
            raise AssertionError(f'no kernel {key} destroy notification: {result}')
        time.sleep(0.005)


def _not_observed(observer, row):
    result = observer.describe(row)
    assert result['accepted'] is None and result['status'] == 'not_observed', result


def _bad_packets(port, row):
    # Feed only the decoder: do not transmit synthetic netlink messages.
    # This observer never received the fixture's earlier real close events.
    with closing(DestroyEvidence(port=port)) as observer:
        stamp = time.monotonic_ns()
        kernel = (0, 1)  # nl_pid == 0, IPv4 TCP destroy multicast group
        # Wire shape: nlmsghdr + inet_diag_msg. If provenance or truncation
        # checks are dropped, these bytes otherwise match the row exactly.
        diag = bytearray(72)
        diag[:2] = bytes((socket.AF_INET, 7))  # TCP_CLOSE
        struct.pack_into('!HH', diag, 4, row.local[1], row.peer[1])
        diag[8:12], diag[24:28] = row.local[0].packed, row.peer[0].packed
        struct.pack_into('=II', diag, 44, row.cookie & 0xffffffff, row.cookie >> 32)
        matched = struct.pack('=IHHII', 16 + len(diag), 20, 0, 0, 0) + diag
        observer._packet(matched, (1234, 1), 0, stamp)
        observer._packet(matched, kernel, socket.MSG_TRUNC, stamp)
        observer._packet(b'\x00', kernel, 0, stamp)  # incomplete nlmsghdr
        overrun = struct.pack('=IHHII', 16, 4, 0, 0, 0)  # NLMSG_OVERRUN
        observer._packet(overrun, kernel, 0, stamp)
        assert {'malformed', 'unexpected_sender', 'truncated', 'overrun'} <= set(observer.describe(row)['degraded'])
        _not_observed(observer, row)


def self_check():
    with ExitStack() as stack:
        listener = _listener(stack)
        port = listener.getsockname()[1]
        observer = stack.enter_context(closing(DestroyEvidence(port=port)))
        client, accepted = _pair(stack, listener)
        target, upstream = _identity(accepted), _identity(client)
        assert (target.local, target.peer) == (upstream.peer, upstream.local)
        assert target.cookie != upstream.cookie

        # Another flow on the same port is not this socket. Keep the target
        # pair alive while both positive controls below emit real notifications.
        other_client, other_accepted = _pair(stack, listener)
        other = _identity(other_accepted)
        assert other.peer != target.peer and other.cookie != target.cookie
        foreign_listener = _listener(stack)
        foreign_client, foreign_accepted = _pair(stack, foreign_listener)
        foreign = _identity(foreign_accepted)
        _reset(foreign_accepted, foreign_client)
        exact = _after_close(observer, other_accepted, other_client, other, 'accepted')
        assert exact['status'] == 'observed'
        for wrong in (target, foreign, other._replace(cookie=target.cookie),
                      other._replace(peer=target.peer), other._replace(role='backend_client'),
                      other._replace(peer=(IPv4Address('127.0.0.2'), other.peer[1]))):
            _not_observed(observer, wrong)

        # Same tuple reversed has diagnostic value, not a backend close. Even
        # substituting the actual client's cookie may not promote that event.
        reverse = _after_close(observer, client, accepted, target, 'reverse_tuple_only')
        assert reverse['accepted'] is None and reverse['status'] == 'not_observed'
        _not_observed(observer, target._replace(cookie=upstream.cookie))
        _bad_packets(port, target)
