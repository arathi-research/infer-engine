"""Batch-scoped accept(2) evidence from the pinned Strata listener (Linux)."""
from dataclasses import dataclass
import json
import os
import time

from coding_cpu_router_evidence import PrivateEvidenceSocket, _DELIVERY_NS, _ID, _RETAIN_NS, _unique


@dataclass
class Accepted:
    at_ns: int
    received_ns: int
    leg: tuple
    spent: bool = False


class AcceptEvidence(PrivateEvidenceSocket):
    name = 'iq3-bench-accept.sock'
    # Includes coordinator status/slots connections. Bound both memory and
    # drain work; loss of supplemental evidence does not make live FDs invalid.
    capacity = 2048
    drain_limit = 64

    def __init__(self, pid, invocation, directory=None):
        if type(pid) is not int or pid <= 1 or not _ID.fullmatch(invocation):
            raise ValueError('invalid backend evidence source')
        self.credentials = [(pid, os.getuid(), os.getgid())]
        self.invocation = invocation
        self.degraded = False
        self.duplicates = 0
        super().__init__(directory)

    def _decode(self, data, since, now):
        try:
            r = json.loads(data.decode('ascii'), object_pairs_hook=_unique)
        except (ValueError, RecursionError):
            return None
        if (type(r) is not dict or r.keys() != {'version', 'at_ns', 'invocation', 'leg'} or
                type(r['version']) is not int or r['version'] != 1 or r['invocation'] != self.invocation or
                type(r['at_ns']) is not int or not max(since, now-_DELIVERY_NS) <= r['at_ns'] <= now):
            return None
        leg = r['leg']
        if (type(leg) is not list or len(leg) != 5 or any(type(v) is not int for v in leg) or
                leg[0] != 8080 or not 0 < leg[1] < 65536 or leg[1] in (8080, 8090, 18080) or
                not 0 <= leg[2] < 2**31 or not all(0 < v < 2**64 for v in leg[3:])):
            return None
        return Accepted(r['at_ns'], now, tuple(leg))

    def collect(self, since_ns):
        if self.degraded:
            return
        cutoff = max(since_ns, time.monotonic_ns() - _RETAIN_NS)
        self.records = {k: r for k, r in self.records.items() if r.at_ns >= cutoff}
        for _ in range(self.drain_limit):
            try:
                packet = self.packet()
            except BlockingIOError:
                return
            if packet is None:
                break
            data, credentials = packet
            if credentials != self.credentials:
                continue
            receipt = self._decode(data, since_ns, time.monotonic_ns())
            if receipt is None:
                continue
            cookie = receipt.leg[4]
            if cookie in self.records:
                # A socket has exactly one accept. Neither copy is evidence,
                # even if their otherwise plausible payloads differ.
                self.records[cookie].spent = True
                self.duplicates += 1
                continue
            if len(self.records) >= self.capacity:
                break
            self.records[cookie] = receipt
            self.received += 1
        self.records.clear()
        self.degraded = True

    def peek(self, leg):
        """Read-only positive join; never redeem the stale-FD exception."""
        r = self.records.get(leg[4])
        return r if r is not None and not r.spent and r.leg == leg else None

    def take(self, leg):
        r = self.records.get(leg[4])
        if r is not None and not r.spent and r.leg == leg:
            r.spent = True  # keep a tombstone for replay rejection
            return r
        return None
