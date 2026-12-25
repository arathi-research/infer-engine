"""One fixed-IQ coordinator's bounded cache of authenticated router socket receipts (Linux)."""
from __future__ import annotations

import array
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import socket
import stat
import struct
import tempfile
import time


_NAME = 'iq3-bench-evidence.sock'
_CAPACITY = 64
_MAX_BYTES = 512
# Polling is once per second. Reject late *delivery* separately from a receipt
# retained during a live generation (the harness request deadline is 120 s).
_DELIVERY_NS = 3_000_000_000
_RETAIN_NS = 120_000_000_000
_UCRED = struct.Struct('=iii')
_RXQ_OVFL = getattr(socket, 'SO_RXQ_OVFL', 40)
_CONTROL = socket.CMSG_SPACE(_UCRED.size) + socket.CMSG_SPACE(4)
_ID = re.compile('[0-9a-f]{32}')


@dataclass(frozen=True)
class Receipt:
    at_ns: int
    received_ns: int
    up: tuple
    down: tuple
    purpose: str = 'legacy'


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError('duplicate evidence field')
    return dict(items)


def _decode(data, now, since, invocation, generation, candidate=False):
    try:
        r = json.loads(data.decode('ascii'), object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return None
    fields = {'version','at_ns','invocation','generation','up','down'}
    if candidate:
        fields.add('purpose')
    if (not isinstance(r, dict) or r.keys() != fields or
            (candidate and r['purpose'] not in ('metadata', 'dispatch')) or
            type(r['version']) is not int or r['version'] != (2 if candidate else 1) or type(r['at_ns']) is not int or
            not max(since, now - _DELIVERY_NS) <= r['at_ns'] <= now or
            r['invocation'] != invocation or r['generation'] != generation):
        return None
    up, down = r['up'], r['down']
    for leg in (up, down):
        if (type(leg) is not list or len(leg) != 5 or any(type(i) is not int for i in leg) or
                not all(0 < p <= 65535 for p in leg[:2]) or not 0 <= leg[2] < 2**31 or
                not all(0 < i < 2**64 for i in leg[3:])):
            return None
    if (up[1] != 8080 or down[0] != 8090 or up[0] in (8080,8090,18080) or down[1] in (8080,8090,18080) or
            any(up[i] == down[i] for i in (2,3,4))):
        return None
    return Receipt(r['at_ns'], now, tuple(up), tuple(down), r.get('purpose', 'legacy'))


class PrivateEvidenceSocket:
    """Private, bounded datagram transport shared by the two independent observers."""
    name: str

    def __init__(self, directory=None):
        uid = os.getuid()
        self.records = {}
        self.sock = self.node = self.directory = None
        runtime = Path('/run/user')/str(uid) if directory is None else directory
        self.directory = os.open(runtime, os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        self.received = self.matched = 0
        try:
            parent = os.fstat(self.directory)
            if parent.st_uid != uid or stat.S_IMODE(parent.st_mode) != 0o700:
                raise PermissionError('unsafe router evidence directory')
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM | socket.SOCK_NONBLOCK)
            self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_PASSCRED, 1)
            self.sock.setsockopt(socket.SOL_SOCKET, _RXQ_OVFL, 1)
            # Publish only after mode and identity are pinned, atomically without
            # replacement. A failure between bind and open leaves no public path.
            with tempfile.TemporaryDirectory(dir=f'/proc/self/fd/{self.directory}') as stage:
                path = os.path.join(stage, 'rx')
                self.sock.bind(path)
                self.node = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
                node = os.fstat(self.node)
                if not stat.S_ISSOCK(node.st_mode) or node.st_uid != uid:
                    raise PermissionError('unidentified router evidence socket')
                os.chmod(f'/proc/self/fd/{self.node}', 0o600)
                os.link(path, self.name, dst_dir_fd=self.directory, follow_symlinks=False)
        except BaseException:
            self.close(publishing=True)
            raise

    def close(self, *, publishing=False):
        try:
            if self.node is not None:
                try:
                    current = os.stat(self.name, dir_fd=self.directory, follow_symlinks=False)
                except FileNotFoundError:
                    if not publishing:
                        raise
                else:
                    if os.path.samestat(current, os.fstat(self.node)):
                        os.unlink(self.name, dir_fd=self.directory)
                    elif not publishing:
                        raise RuntimeError('router evidence path replaced')
        finally:
            if self.node is not None:
                os.close(self.node)
                self.node = None
            if self.sock is not None:
                self.sock.close()
                self.sock = None
            if self.directory is not None:
                os.close(self.directory)
                self.directory = None
            self.records.clear()

    def packet(self):
        """Kernel credentials only. None signals a truncated/ambiguous delivery."""
        data, control, flags, _ = self.sock.recvmsg(_MAX_BYTES, _CONTROL, socket.MSG_CMSG_CLOEXEC)
        creds = []
        invalid = flags & (socket.MSG_CTRUNC | socket.MSG_TRUNC)
        for level, kind, buf in control:
            if level == socket.SOL_SOCKET and kind == socket.SCM_RIGHTS:
                # recvmsg installs even unwanted descriptors; never leak one.
                fds = array.array('i')
                fds.frombytes(buf[:len(buf)//fds.itemsize*fds.itemsize])
                for fd in fds:
                    os.close(fd)
                invalid = True
            elif level == socket.SOL_SOCKET and kind == socket.SCM_CREDENTIALS and len(buf) == _UCRED.size:
                creds.append(_UCRED.unpack(buf))
            else:
                # Includes SO_RXQ_OVFL: don't rely on an incomplete stream.
                invalid = True
        return None if invalid else (data, creds)


class RouterEvidence(PrivateEvidenceSocket):
    name = _NAME
    losses = 0

    def collect(self, pid, invocation, generation, since_ns, *, candidate=False):
        """Only called for pinned, measured C/D samples, before the TCP snapshot."""
        now = time.monotonic_ns()
        cutoff = max(since_ns, now - _RETAIN_NS)
        self.records = {k: r for k, r in self.records.items() if r.at_ns >= cutoff}
        if not (_ID.fullmatch(invocation) and _ID.fullmatch(generation)):
            self.losses += 1
            self.records.clear()
            return
        # At most 36 writer grants and two authenticated legs per grant in
        # a screen cell. Retain both generations of evidence, never unbounded.
        capacity = 128 if candidate else _CAPACITY
        for _ in range(_CAPACITY):
            try:
                packet = self.packet()
            except BlockingIOError:
                return
            if packet is None:
                self.losses += 1
                self.records.clear()
                return
            data, creds = packet
            if creds != [(pid, os.getuid(), os.getgid())]:
                continue
            now = time.monotonic_ns()
            receipt = _decode(data, now, since_ns, invocation, generation, candidate)
            if receipt is None:
                continue
            key = (pid, invocation, generation, receipt.up)
            if key in self.records or len(self.records) >= capacity:
                self.losses += 1
                self.records.clear()
                return
            self.records[key] = receipt
            self.received += 1
        # Never spend unbounded time draining a flooded socket, nor rely on an
        # ambiguous/incomplete batch when the bounded drain did not reach EAGAIN.
        self.losses += 1
        self.records.clear()

    def peek(self, pid, invocation, generation, up):
        return self.records.get((pid, invocation, generation, up))

    def take(self, pid, invocation, generation, up):
        return self.records.pop((pid, invocation, generation, up), None)
