"""Private-pipe GPU grants and same-connection Linux socket attribution."""
from contextlib import contextmanager
import http.client
import os
import socket
import struct
import sys
import time
import urllib.request


PICKER_PORT = 8090


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def socket_leg(sock, port):
    require(sock.family == socket.AF_INET and sock.type == socket.SOCK_STREAM and
            sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 1) == b'\x01',
            'worker socket not established IPv4 TCP')
    host, local = sock.getsockname()
    peer, remote = sock.getpeername()
    require(host == peer == '127.0.0.1' and remote == port and local != port,
            'worker socket not the loopback picker client')
    fd = sock.fileno()
    ino = os.fstat(fd).st_ino
    cookie = int.from_bytes(sock.getsockopt(socket.SOL_SOCKET, getattr(socket, 'SO_COOKIE', 57), 8), sys.byteorder)
    require(ino > 0 and cookie > 0 and os.readlink(f'/proc/self/fd/{fd}') == f'socket:[{ino}]',
            'worker socket has no kernel identity')
    return local, remote, fd, ino, cookie


def verify_kernel_socket(local, peer, inode, cookie):
    # Linux inet_diag_req_v2 exact lookup. Unlike an ss census this does not
    # enumerate the host, revisit a missing row, or authorize any other leg.
    addr = socket.inet_aton('127.0.0.1') + bytes(12)
    sockid = struct.pack('!HH', local, peer) + addr * 2 + struct.pack('=III', 0, cookie & 0xffffffff, cookie >> 32)
    payload = struct.pack('=BBBBI', socket.AF_INET, socket.IPPROTO_TCP, 0, 0, 2) + sockid
    header = struct.pack('=IHHII', 16 + len(payload), 20, 1, 1, 0)  # SOCK_DIAG_BY_FAMILY, NLM_F_REQUEST
    with socket.socket(socket.AF_NETLINK, socket.SOCK_RAW, 4) as diag:  # NETLINK_SOCK_DIAG
        diag.settimeout(1)
        diag.sendto(header + payload, (0, 0))
        raw, source = diag.recvfrom(65536)
    require(source == (0, 0) and len(raw) >= 88 and struct.unpack_from('=H', raw, 4)[0] == 20 and
            raw[16:18] == bytes((socket.AF_INET, 1)) and raw[20:68] == sockid and
            struct.unpack_from('=II', raw, 80) == (os.getuid(), inode), 'worker kernel socket identity differs')


class WorkerGate:
    def __init__(self, pipe, deadline, port=PICKER_PORT):
        self.pipe, self.deadline, self.port = pipe, deadline, port
        self.grant = self.request_start = self.transport_end = None

    def recv(self, until):
        end = min(self.deadline, until)
        left = end - time.monotonic()
        require(left > 0 and self.pipe.poll(left) and time.monotonic() <= end, 'worker dispatch ACK deadline')
        return self.pipe.recv()

    @contextmanager
    def __call__(self, lane):
        self.pipe.send(('enter', lane))
        ticket = self.recv(self.deadline)
        if lane != 'gpu':
            require(ticket == lane, 'invalid worker lane ticket')
            try:
                yield
            finally:
                self.pipe.send(('leave', lane))
            return
        require(self.grant is None and isinstance(ticket, tuple) and len(ticket) == 2 and ticket[0] == 'gpu' and
                type(ticket[1]) is int and ticket[1] > 0, 'invalid worker GPU ticket')
        self.grant = ticket[1]
        try:
            yield
        finally:
            self.pipe.send(('release', (self.grant, self.request_start, self.transport_end, time.monotonic_ns())))
            require(self.recv(time.monotonic()+5) == ('released', self.grant), 'invalid GPU release ACK')
            self.grant = self.request_start = self.transport_end = None

    def connected(self, sock, until):
        require(self.grant is not None and self.request_start is None, 'unexpected worker reconnect')
        leg = socket_leg(sock, self.port)
        at = time.monotonic_ns()
        require(leg == socket_leg(sock, self.port), 'worker FD changed around connection receipt')
        self.pipe.send(('connected', (self.grant, *leg, at)))
        require(self.recv(until) == ('connected', self.grant), 'invalid worker connection ACK')
        self.request_start = time.monotonic_ns()

    def completed(self, at_ns):
        require(self.request_start is not None and self.transport_end is None and at_ns >= self.request_start,
                'invalid worker transport completion')
        self.transport_end = at_ns


class AttributedHTTP(urllib.request.HTTPHandler):
    def __init__(self, gate):
        super().__init__()
        self.gate = gate

    def http_open(self, req):
        gate = self.gate
        until = time.monotonic() + req.timeout

        class Connection(http.client.HTTPConnection):
            def connect(self):
                super().connect()
                try:
                    gate.connected(self.sock, until)
                except BaseException:
                    self.close()
                    raise

        return self.do_open(Connection, req)
