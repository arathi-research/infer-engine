"""Passive Linux IPv4 TCP destroy diagnostics. Never evidence of live ownership."""
from collections import deque
import errno
from ipaddress import IPv4Address
import socket
import struct
import time


_TCP_DESTROY = 1  # SKNLGRP_INET_TCP_DESTROY, also its multicast group bitmask
_SOCK_DIAG_BY_FAMILY = 20
_NLMSG = struct.Struct('=IHHII')
_TTL_NS = 5_000_000_000
_CAPACITY = 256


class DestroyEvidence:
    """Single census reader; subscribes but never sends a request or waits."""

    def __init__(self, port=8080):
        self.port = port
        self._events = deque(maxlen=_CAPACITY)
        self._degraded = set()
        self._sock = socket.socket(socket.AF_NETLINK, socket.SOCK_RAW | socket.SOCK_NONBLOCK | socket.SOCK_CLOEXEC,
                                   getattr(socket, 'NETLINK_SOCK_DIAG', 4))
        try:
            self._sock.bind((0, _TCP_DESTROY))
        except BaseException:
            self._sock.close()
            raise

    def close(self):
        self._sock.close()

    def _expire(self, now):
        while self._events and self._events[0][0] < now - _TTL_NS:
            self._events.popleft()

    def drain(self):
        self._expire(time.monotonic_ns())
        # Bound even a flood of irrelevant notifications on this namespace.
        for _ in range(64):
            try:
                data, _, flags, sender = self._sock.recvmsg(8192)
            except BlockingIOError:
                return
            except OSError as exc:
                if exc.errno == errno.ENOBUFS:
                    self._degraded.add('enobufs')
                    continue
                self._degraded.add('receive_error')
                return
            self._packet(data, sender, flags, time.monotonic_ns())
        self._degraded.add('drain_limit')

    def _packet(self, data, sender, flags, received_ns):
        # sockaddr_nl comes from recvmsg, not from bytes a sender can supply.
        if sender != (0, _TCP_DESTROY):
            self._degraded.add('unexpected_sender')
            return
        if flags & (socket.MSG_TRUNC | socket.MSG_CTRUNC):
            self._degraded.add('truncated')
            return
        pos = 0
        while pos < len(data):
            if len(data) - pos < _NLMSG.size:
                self._degraded.add('malformed')
                return
            length, kind, _, seq, pid = _NLMSG.unpack_from(data, pos)
            if length < _NLMSG.size or length > len(data) - pos:
                self._degraded.add('malformed')
                return
            if kind == 4:  # NLMSG_OVERRUN
                self._degraded.add('overrun')
            elif kind == 2:  # NLMSG_ERROR
                self._degraded.add('netlink_error')
            elif kind == _SOCK_DIAG_BY_FAMILY:
                if length < _NLMSG.size + 72 or seq or pid:
                    self._degraded.add('malformed')
                    return
                base = pos + _NLMSG.size  # struct inet_diag_msg, before optional attributes
                if data[base] == socket.AF_INET and data[base + 8] == data[base + 24] == 127:
                    sport, dport = struct.unpack_from('!HH', data, base + 4)
                    if sport and dport and self.port in (sport, dport):
                        low, high = struct.unpack_from('=II', data, base + 44)
                        cookie = low | (high << 32)
                        if cookie not in (0, 0xffffffffffffffff):
                            local = (data[base + 8:base + 12], sport)
                            peer = (data[base + 24:base + 28], dport)
                            if len(self._events) == _CAPACITY:
                                self._degraded.add('capacity')
                            self._events.append((received_ns, local, peer, cookie, data[base + 1]))
            pos += (length + 3) & ~3

    def describe(self, row):
        """Newest matching receipts, not close times. Absence does not imply liveness."""
        self._expire(time.monotonic_ns())
        accepted = reverse = None
        if (row is not None and row.role == 'backend_accepted' and row.local[1] == self.port and
                all(isinstance(host, IPv4Address) and host.is_loopback for host, _ in (row.local, row.peer))):
            local, peer = ((host.packed, port) for host, port in (row.local, row.peer))
            for received_ns, src, dst, cookie, state in reversed(self._events):
                exact = src == local and dst == peer and cookie == row.cookie
                if not ((exact and accepted is None) or (src == peer and dst == local and reverse is None)):
                    continue
                event = dict(received_ns=received_ns, local_port=src[1], peer_port=dst[1], cookie=cookie, state=state)
                if exact:
                    accepted = event
                else:
                    reverse = event
                if accepted is not None and reverse is not None:
                    break
        return dict(status='observed' if accepted else 'not_observed', accepted=accepted,
                    reverse_tuple_only=reverse, degraded=sorted(self._degraded))
