"""Optional Linux socket-identity witness for the backend's synchronous accept hook."""
import json
import os
import re
import socket
import stat
import struct
import time


_SINK = f'/run/user/{os.getuid()}/iq3-bench-accept.sock'
_PORT = 8080
_COOKIE = getattr(socket, 'SO_COOKIE', 57)


def _leg(sock, port):
    if (not isinstance(sock, socket.socket) or sock.family != socket.AF_INET
            or sock.type != socket.SOCK_STREAM):
        return None
    local, sport = sock.getsockname()
    peer, dport = sock.getpeername()
    if (local != '127.0.0.1' or peer != '127.0.0.1' or sport != port
            or sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 1) != b'\x01'):
        return None
    fd = sock.fileno()
    inode = os.fstat(fd).st_ino
    raw = sock.getsockopt(socket.SOL_SOCKET, _COOKIE, 8)
    if len(raw) == 8:
        cookie, = struct.unpack('=Q', raw)
        if inode and cookie:
            return (sport, dport, fd, inode, cookie)
    return None


def _emit_accepted(sock, sink, port):
    try:
        # A missing sink costs one syscall and never inspects the accepted socket.
        node = os.open(sink, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            st = os.fstat(node)
            if (not stat.S_ISSOCK(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o600
                    or st.st_uid != os.getuid()):
                return
            invocation = os.environ.get('INVOCATION_ID', '')
            if not re.fullmatch('[0-9a-f]{32}', invocation):
                return
            leg = _leg(sock, port)
            if leg is None:
                return
            at_ns = time.monotonic_ns()
            if leg != _leg(sock, port):
                return
            payload = json.dumps(dict(version=1, at_ns=at_ns, invocation=invocation, leg=leg),
                                 separators=(',', ':')).encode('ascii')
            # Resolve the pinned socket inode, never a replacement at its pathname.
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK) as sender:
                sender.sendto(payload, f'/proc/self/fd/{node}')
        finally:
            os.close(node)
    except (OSError, ValueError):
        # Absent/full observer, unavailable kernel identity, or a closed socket.
        # Never retry, log, or change any serving socket state.
        return


def emit_accepted(sock):
    """Called on the actual socket returned by accept, before dispatching HTTP."""
    _emit_accepted(sock, _SINK, _PORT)
