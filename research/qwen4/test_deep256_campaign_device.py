"""The supervisor must never acknowledge truncated or misattributed device work."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import deep256_campaign_device as device
from test_deep256_campaign_down import full_frame, phase0, timing_rows, ndjson


class Protocol(unittest.TestCase):
    def receive(self, data, marker, limit, *, text_rows=None):
        with tempfile.TemporaryFile() as f:
            f.write(data)
            f.seek(0)
            return device._receive(SimpleNamespace(stdout=f), marker, limit,
                                   SimpleNamespace(budget=lambda: 1), device.now()+5, text_rows=text_rows)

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

    def test_cpu_cuda_cells_must_have_exact_framing_before_acknowledgement(self):
        payload = b'{}\n' * 32
        self.assertEqual(self.receive(payload+b'D', b'D', 65536, text_rows=32), payload)
        for frame in (payload[:-3]+b'D', payload+b'{}\nD', payload[:-1]+b'D', payload+b'D!'):
            with self.assertRaises(EOFError):
                self.receive(frame, b'D', 65536, text_rows=32)

    def test_cuda_errors_are_not_parity_rejections(self):
        parity = b'cuda-down: parity: phase 2 is not bitwise equal\n'
        self.assertTrue(device._diagnosed_rejection(2, parity))
        for rc, error in ((3, parity), (2, b'cuda-down: allocate fixture: out of memory\n'),
                          (3, b'cuda-down: runtime: allocate fixture: out of memory\n'),
                          (2, parity+b'unattributed failure\n'), (2, parity[:-1])):
            self.assertFalse(device._diagnosed_rejection(rc, error))

    def test_failure_during_a_silent_stream_prevents_ack(self):
        with tempfile.TemporaryFile() as f, patch.object(device.select, 'select', return_value=([], [], [])):
            observer = Mock(side_effect=[None, device.h.Blocked('foreign device')])
            with self.assertRaisesRegex(device.h.Blocked, 'foreign device'):
                device._receive(SimpleNamespace(stdout=f), b'D', device.down.PHASE2_MAX_BYTES,
                                SimpleNamespace(budget=lambda: 1), device.now()+5, observer)

    def test_active_or_unproven_paging_and_counter_faults_are_not_local_rejections(self):
        before = dict(pswpin=7, pswpout=9, oom_kill=0)
        read = dict(before, pswpin=9)
        for gone, after in ((read, read), (None, read), (before, dict(before, pswpin=6)),
                            (before, dict(read, pswpout=10)), (before, dict(read, oom_kill=1)),
                            (dict(before, pswpout=8), before)):
            with self.subTest(gone=gone, after=after), self.assertRaises(device.h.Blocked):
                device._check_paging(before, gone, after)

    def test_last_drain_counter_change_preserves_only_rejected_evidence(self):
        with ExitStack() as stack:
            work = Path(stack.enter_context(tempfile.TemporaryDirectory()))
            raw = ndjson(timing_rows())
            counters = dict(pswpin=7, pswpout=9, oom_kill=0, gpu_free_mib=23000, mem_available_bytes=54 << 30)
            late = dict(counters, pswpin=9)
            sample = dict(memory=counters, observed=device.now())
            unit = dict(MainPID='11', Transient='yes', InvocationID='worker', ActiveState='inactive')
            api = SimpleNamespace(LOCAL_UNIT='test', unit_info=lambda name: unit)
            owner = dict(group='worker', invocation='worker', boot='boot')
            spec = dict(cwd=str(work), argv=[], stdout_max_bytes=device.down.PHASE2_MAX_BYTES)
            win = SimpleNamespace(work=work, plan=dict(spec=dict(symbols={}, probes={'phase2': spec})),
                                  owner=owner, budget=lambda *args: 1, lane=Mock(), begin_unit=Mock(), end_unit=Mock())

            def mock(obj, name, value=None, **kw):
                return stack.enter_context(patch.object(obj, name, return_value=value, **kw))

            fake = MagicMock()
            fake.__enter__.return_value = fake
            fake.wait.return_value = 0
            fake.stdin.write.return_value = 1
            fake.stdout.read.return_value = b''
            mock(device.subprocess, 'Popen', fake)
            mock(device.h, 'TrialRuntime', api)
            mock(device.h, 'clients')
            mock(device.h, 'unowned')
            mock(device.h.hr, 'assert_switch_lease')
            mock(device.h.hr, 'inventory', ([], []))
            mock(device.h.hr, 'group_stat', dict(status='gone'))
            mock(device.h.rt, 'memory_sample', side_effect=[counters]*8+[late]*4)
            mock(device.h.rt, 'boot_id', 'boot')
            mock(device.h.rt, 'identity', dict(pid=11))
            mock(device.guard, 'units', {'test': unit})
            mock(device.guard, 'binding', dict(group='worker', invocation='worker'))
            mock(device, '_receive', side_effect=[b'', b'', raw])
            mock(device, '_sample', sample)
            mock(device.time, 'sleep')
            mock(device.down, 'phase0_evidence', dict(passed=True))
            decide = mock(device.down, 'decide')
            probe = device._probe

            def intercept(w, name, validate, capture=None):
                if name == 'phase2':
                    return probe(w, name, validate, capture)
                return b'full-phase'

            def finish(compare):
                try:
                    compare(win)
                except device.panel.Invalid:
                    win.end_unit.assert_called_once_with('test')
                    self.assertFalse((work/'rejected-phase2.bin').exists())
                    raise
                self.fail('accepted post-exit paging')

            win.execute = finish
            mock(device, '_probe', side_effect=intercept)
            with self.assertRaisesRegex(device.panel.Invalid, 'host swap-in after CUDA exit'):
                device.execute(win, None, lambda: None)
            self.assertEqual(len((work/'phase2/release.jsonl').read_text().splitlines()), 10)
            self.assertEqual(json.loads((work/'phase2/exit.json').read_text()),
                             dict(rc=0, clean=True, parity_rejected=False))
            file = work/'rejected-phase2.bin'
            self.assertEqual(file.read_bytes(), raw)
            self.assertEqual(file.stat().st_mode & 0o777, 0o400)
            rejected = json.loads((work/'rejected-phase2.json').read_text())
            self.assertEqual(rejected['sha256'], hashlib.sha256(raw).hexdigest())
            self.assertEqual(rejected['host']['at_done']['pswpin'], 7)
            self.assertEqual(rejected['host']['after']['pswpin'], 9)
            self.assertFalse(rejected['scoreable'])
            self.assertFalse((work/'events.jsonl').exists() or (work/'device.json').exists())
            decide.assert_not_called()

    def test_rejection_never_overwrites_a_prior_observation_or_follows_a_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root/'other'
            target.write_bytes(b'original')
            (root/'rejected-phase2.bin').symlink_to(target)
            with self.assertRaises(FileExistsError):
                device._record_rejection(root, {'payload': b'changed'})
            self.assertEqual(target.read_bytes(), b'original')

    def test_unbound_process_must_not_replace_a_foreign_generation(self):
        api = SimpleNamespace(LOCAL_UNIT='test', unit_info=lambda name: dict(InvocationID='other'))
        win = SimpleNamespace(owner={'boot': 'boot'}, end_unit=Mock())
        with patch.object(device.h.rt, 'boot_id', return_value='boot'):
            with self.assertRaisesRegex(device.h.Blocked, 'unattributed CUDA startup'):
                device._drain(win, api, None, None)
        win.end_unit.assert_not_called()

    def test_cgroup_owner_change_aborts_before_ack(self):
        win = SimpleNamespace(budget=lambda: 1, lane=SimpleNamespace(check=lambda: None))
        owner = dict(invocation='bound', group='group', inode=1)
        with patch.object(device.h, 'clients'), patch.object(device.guard, 'units', return_value={
                'device': dict(InvocationID='different', ControlGroup='group', ActiveState='active', SubState='running')}):
            with self.assertRaisesRegex(device.h.Blocked, 'owner changed'):
                device._sample(win, 'device', {}, owner, {}, 'R')
