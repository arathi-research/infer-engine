"""The supervisor must never acknowledge truncated or misattributed device work."""
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import deep256_campaign_device as device
from test_deep256_campaign_down import full_frame, phase0, timing_rows, ndjson


class Protocol(unittest.TestCase):
    def receive(self, data, marker, limit):
        with tempfile.TemporaryFile() as f:
            f.write(data)
            f.seek(0)
            return device._receive(SimpleNamespace(stdout=f), marker, limit,
                                   SimpleNamespace(budget=lambda: 1), device.now()+5)

    def test_only_exact_checkpoint_admits_cuda(self):
        for data in (b'G', b'RR', b'\nR'):
            with self.assertRaises(device.h.Blocked):
                self.receive(data, b'R', 0)
        self.assertEqual(self.receive(b'R', b'R', 0), b'')

    def test_truncation_and_interior_markers_are_not_an_ack(self):
        frame = bytearray(phase0(0, full_frame()))
        frame[65535] = ord('D')
        n = len(frame)+4096
        with self.assertRaises(EOFError):
            self.receive(frame[:-1]+b'D', b'D', n)
        self.assertEqual(self.receive(frame+b'D', b'D', n), frame)
        timing = ndjson(timing_rows())
        with self.assertRaises(EOFError):
            self.receive(timing.split(b'\n', 1)[1]+b'D', b'D', device.down.PHASE2_MAX_BYTES)
        self.assertEqual(self.receive(timing+b'D', b'D', device.down.PHASE2_MAX_BYTES), timing)

    def test_cgroup_owner_change_aborts_before_ack(self):
        win = SimpleNamespace(budget=lambda: 1, lane=SimpleNamespace(check=lambda: None))
        owner = dict(invocation='bound', group='group', inode=1)
        with patch.object(device.h, 'clients'), patch.object(device.guard, 'units', return_value={
                'device': dict(InvocationID='different', ControlGroup='group', ActiveState='active', SubState='running')}):
            with self.assertRaisesRegex(device.h.Blocked, 'owner changed'):
                device._sample(win, 'device', {}, owner, {}, 'R')
