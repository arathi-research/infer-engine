import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import deep256_campaign_guard as guard
from native_arm_proof import verify


BOOT = '146f43b3-91f7-44ec-9794-8e4359173c0d'
UNIT = 'deep256-abcdef1234567890abcd.service'
GROUP = '/user.slice/user-1000.slice/user@1000.service/app.slice/' + UNIT
INVOCATION = '1c2d3e4f' * 4
BINARY_SHA = '4a' * 32
PID, INODE = 1234, 3210
GIB = 1 << 30


def memory(ms, *, gpu, available, pswpin=7):
    ns = ms * 1_000_000
    return {'at': '2026-03-19T13:13:13.0+00:00', 'monotonic': ns / 1e9, 'end_ns': ns,
            'gpu_free_mib': gpu, 'mem_available_bytes': available * GIB, 'pswpin': pswpin,
            'pswpout': 11, 'oom_kill': 3}


def group(*, gone=False, populated=1):
    binding = {'group': GROUP, 'invocation': INVOCATION}
    if gone:
        return dict(binding, status='gone')
    return dict(binding, status='observed', inode=INODE, device=29, populated=populated,
                **{'memory.stat': {'pswpin': 0, 'pswpout': 0},
                   'memory.events': {'low': 0, 'high': 0, 'max': 0, 'oom': 0, 'oom_kill': 0},
                   'memory.current': 40 * GIB, 'memory.swap.current': 0,
                   'memory.swap.max': '0', 'memory.pressure': 'some avg10=0.00 total=0'})


def live(phase, ms, pids=None):
    row = dict(phase=phase, at=1_780_000_000 + ms / 1e3, observed=(ms + 150) / 1e3,
               memory=memory(ms, gpu=1700, available=10))
    if phase != 'startup':
        row.update(cg=group(), pids=pids)
    return row


def release(ms, count):
    return dict(count=count, at=1_780_000_000 + ms / 1e3, observed=(ms + 200) / 1e3,
                unit=dict(ActiveState='inactive', SubState='dead', LoadState='not-found', MainPID='0',
                          InvocationID='', ControlGroup='', ExecMainStatus='0', Result='success'),
                cg=group(gone=True), memory=memory(ms, gpu=5000, available=54))


class ArmProofTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        run = Path(temporary.name)
        self.folder = run / 'comparison' / 'A1'
        self.folder.mkdir(parents=True)
        self.binary = run / 'infer-reference'
        self.argv = ['--pack', str(run / 'model'), '--requests-file', str(run / 'requests.json'),
                     '--guarded', '--boundary-file', str(self.folder / 'boundary.jsonl'),
                     '--boundary-id', '59' * 32]
        cmd = ['systemd-run', '--user', '--quiet', '--pipe', '--collect', '--wait', '--unit=' + UNIT,
               '--working-directory=' + str(self.folder), '--property=Type=exec', '--property=KillMode=control-group',
               '--property=RuntimeMaxSec=145s', '--property=TimeoutStopSec=5s', '--property=MemoryMax=53G',
               '--property=MemorySwapMax=0', '--property=TasksMax=512', '--property=LimitCORE=0',
               '--property=UMask=0077', '--property=Restart=no', '/usr/bin/env', '-i', 'HOME=' + str(self.folder),
               'PATH=/usr/bin:/bin', 'CUDA_VISIBLE_DEVICES=0', 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
               str(self.binary), *self.argv]
        self.track = guard.NATIVE_PARITY
        self.initial_folder = self.folder
        self.command_prefix = cmd[:-len(self.argv) - 1]
        self.records = {
            'request.json': [dict(command=cmd, before=memory(100_000, gpu=3200, available=55),
                                  binary_sha256=BINARY_SHA)],
            'owner.json': [dict(owner=dict(unit=UNIT, invocation=INVOCATION, group=GROUP, inode=INODE, boot=BOOT),
                                identity=dict(boot_id=BOOT, pid=PID, starttime=9910))],
            'receipt.json': [dict(rc=0, rows=5, bytes=234, elapsed_s=20.6, load_at=104.0, output_at=105.8,
                                  load_and_generate_s=105.8 - 104.0)],
            'safety.jsonl': [live('startup', 101_000), live('R', 102_000, []), live('initializing', 103_000, [PID]),
                             live('G', 103_700, [PID]), live('running', 105_000, [PID]), live('D', 106_000, [PID])],
            'release.jsonl': [release(110_500 + i * 1000, i + 1) for i in range(10)],
        }

    def write(self, records):
        for name, rows in records.items():
            (self.folder / name).write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')

    def check(self, records):
        self.write(records)
        return verify(self.folder, self.binary, self.argv, BINARY_SHA, BOOT, track=self.track)

    def changed(self, name, path, value):
        records = copy.deepcopy(self.records)
        parent = records[name]
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = value
        return records

    def test_return_covers_admission_live_and_drain(self):
        self.assertEqual(self.check(self.records), dict(invocation=INVOCATION, unit=UNIT, first=100.0, last=119.7,
                                                        samples=17, min_gpu_mib=1700,
                                                        min_available_bytes=10 * GIB, bytes=234))

    def invocation(self, folder, binary, argv, rows):
        prefix = self.command_prefix.copy()
        for kind in ('--working-directory=', 'HOME='):
            prefix[prefix.index(kind + str(self.initial_folder))] = kind + str(folder)
        records = self.changed('request.json', (0, 'command'), [*prefix, str(binary), *argv])
        records['receipt.json'][0]['rows'] = rows
        self.folder, self.binary, self.argv = folder, binary, argv
        return records

    def session(self, arm='A1', rows=13):
        self.track = guard.NATIVE_SESSION
        run = self.folder.parent.parent
        folder = run / 'comparison' / arm
        folder.mkdir(exist_ok=True)
        argv = ['--pack', str(run/'model'), '--native', str(run/'weights'), '--ple-gguf', str(run/'ple'),
                '--context', '262144', '--workers', '13', '--expert-slots', '4096',
                '--requests-file', str(run/f'requests-{arm[0]}.json'), '--guarded', '--session-cache-mib', '512']
        return self.invocation(folder, run/'infer-engine', argv, rows)

    def test_session_requires_the_full_sequence_and_exports_the_timing_bound(self):
        for arm in ('A1', 'B1', 'B2', 'A2'):
            with self.subTest(arm=arm):
                records = self.session(arm)
                self.assertEqual(self.check(records)['load_and_generate_s'],
                                 records['receipt.json'][0]['load_and_generate_s'])

    def test_canary_cannot_run_a_file_panel_or_reuse_an_old_grant(self):
        for arm in ('A1', 'A2', 'B1'):
            self.session(arm)
            self.track = guard.NATIVE_CANARY
            binary = self.folder.parent.parent/'infer-canary'
            base = [*self.argv[:6], '--guarded']
            for argv in (base, [*base, '--requests-file', '/other'], [*base, '--session-cache-mib', '512']):
                records = self.invocation(self.folder, binary, argv, 27)
                with self.assertRaisesRegex(ValueError, 'invocation|command'):
                    self.check(records)
                cmd = records['request.json'][0]['command']
                cmd[cmd.index('--property=RuntimeMaxSec=145s')] = '--property=RuntimeMaxSec=240s'
                if arm == 'A1' and argv == base:
                    self.assertEqual(self.check(records)['samples'], 17)
                    records['receipt.json'][0]['rows'] -= 1
                    with self.assertRaisesRegex(ValueError, 'receipt'):
                        self.check(records)
                else:
                    with self.assertRaisesRegex(ValueError, 'canary invocation'):
                        self.check(records)

    def test_long_grant_cannot_be_substituted_for_a_short_arm_or_repeated(self):
        for arm in ('A1', 'B1', 'A2'):
            self.session(arm)
            records = self.invocation(self.folder, self.binary, [*self.argv, '--session-gdn', 'host'], 14)
            self.track = guard.NATIVE_LONG
            cmd = records['request.json'][0]['command']
            with self.assertRaisesRegex(ValueError, 'invocation|command'):
                self.check(records)
            cmd[cmd.index('--property=RuntimeMaxSec=145s')] = '--property=RuntimeMaxSec=5400s'
            if arm == 'A1':
                self.assertEqual(self.check(records)['samples'], 17)
                for bad in (13, 15):
                    records['receipt.json'][0]['rows'] = bad
                    with self.assertRaisesRegex(ValueError, 'receipt'):
                        self.check(records)
            else:
                with self.assertRaisesRegex(ValueError, 'session invocation'):
                    self.check(records)
            self.track = guard.NATIVE_GDN
            records['receipt.json'][0]['rows'] = 13
            with self.assertRaisesRegex(ValueError, 'invocation|command'):
                self.check(records)

    def test_gdn_receipt_cannot_swap_placement_or_replay_as_an_older_session(self):
        for arm, mode in (('A1', 'host'), ('B1', 'device'), ('B2', 'device'), ('A2', 'host')):
            self.session(arm)
            base = self.argv
            for suffix in ([], ['--session-gdn', 'host'], ['--session-gdn', 'device'],
                           ['--session-gdn=' + mode], ['--session-gdn', mode] * 2):
                records = self.invocation(self.folder, self.binary, [*base, *suffix], 13)
                with self.subTest(arm=arm, suffix=suffix):
                    self.write(records)
                    if suffix == ['--session-gdn', mode]:
                        proof = verify(self.folder, self.binary, self.argv, BINARY_SHA, BOOT, track=guard.NATIVE_GDN)
                        self.assertEqual(proof['bytes'], records['receipt.json'][0]['bytes'])
                        with self.assertRaisesRegex(ValueError, 'session invocation'):
                            self.check(records)
                    else:
                        with self.assertRaisesRegex(ValueError, 'session invocation'):
                            verify(self.folder, self.binary, self.argv, BINARY_SHA, BOOT, track=guard.NATIVE_GDN)

    def test_first_receipt_cannot_substitute_slots_mode_or_experiment(self):
        for track in (guard.NATIVE_FIRST, guard.NATIVE_QUALIFY):
            with self.subTest(track=track):
                self._check_fixed_arms(track)

    def _check_fixed_arms(self, experiment):
        for arm in ('A1', 'B1', 'B2', 'A2'):
            self.session(arm)
            self.track = experiment
            base = self.argv
            slots, other = ('4096', '8192') if arm[0] == 'A' else ('8192', '4096')
            base[11] = slots
            argv = [*base, '--session-gdn', 'host', '--session-first']
            records = self.invocation(self.folder, self.binary, argv, 13)
            self.assertEqual(self.check(records)['bytes'], records['receipt.json'][0]['bytes'])
            for track in (guard.NATIVE_GDN, guard.NATIVE_SESSION, guard.NATIVE_PARITY):
                with self.subTest(arm=arm, track=track), self.assertRaisesRegex(ValueError, 'session invocation'):
                    verify(self.folder, self.binary, argv, BINARY_SHA, BOOT, track=track)
            for args in ([*argv[:11], other, *argv[12:]], [*argv[:11], 'auto', *argv[12:]],
                         argv[:-1], [*base, '--session-first'], [*argv[:-2], 'device', '--session-first'],
                         [*argv, '--session-first'], [*argv[:-1], '--session-first=1']):
                with self.subTest(arm=arm, args=args), self.assertRaisesRegex(ValueError, 'session invocation'):
                    self.check(self.invocation(self.folder, self.binary, args, 13))

    def test_disputed_pick_probes_are_not_full_repair_or_uninstrumented_receipts(self):
        for arm in ('A1', 'B1', 'B2', 'A2'):
            self.session(arm)
            self.track = guard.NATIVE_RELEASE
            self.argv[11] = '4096' if arm[0] == 'A' else '8192'
            command = [*self.argv, '--session-gdn', 'host', '--session-first', '--session-probe']
            records = self.invocation(self.folder, self.binary, command, 6)
            self.assertEqual(self.check(records)['bytes'], records['receipt.json'][0]['bytes'])
            with self.assertRaisesRegex(ValueError, 'worker receipt'):
                self.check(self.invocation(self.folder, self.binary, command, 13))
            with self.assertRaisesRegex(ValueError, 'session invocation'):
                self.check(self.invocation(self.folder, self.binary, command[:-1], 6))
            self.track = guard.NATIVE_QUALIFY
            with self.assertRaisesRegex(ValueError, 'session invocation'):
                self.check(self.invocation(self.folder, self.binary, command, 13))

    def test_session_rejects_wrong_row_counts_and_size(self):
        records = self.session()
        for rows, size in ((5, 234), (12, 234), (14, 234), (13, 38)):
            records['receipt.json'][0].update(rows=rows, bytes=size)
            with self.subTest(rows=rows, size=size), self.assertRaisesRegex(ValueError, 'worker receipt'):
                self.check(records)

    def test_rejects_invalid_session_even_when_record_and_expected_command_match(self):
        self.session()
        argv, binary = self.argv, self.binary
        run = binary.parent
        for candidate, path in (
                (argv, run/'infer-reference'),
                ([*argv[:-4], str(run/'requests-B.json'), *argv[-3:]], binary),
                ([*argv[:-4], str(self.folder/'requests-A.json'), *argv[-3:]], binary),
                ([*argv[:-4], str(run/'requests.json'), *argv[-3:]], binary),
                ([*argv[:-2], '--session-cache-mib=512'], binary),
                ([*argv[:-1], '1024'], binary),
                ([*argv, '--prefill-mode', 'batched'], binary),
                ([*argv, '--boundary-file', str(self.folder/'boundary.jsonl')], binary),
                ([*argv[:9], '14', *argv[10:]], binary)):
            with self.subTest(argv=candidate, binary=path):
                with self.assertRaisesRegex(ValueError, 'native session invocation'):
                    self.check(self.invocation(self.folder, path, candidate, 13))

    def test_legacy_prefill_keeps_five_rows_and_no_timing_field(self):
        self.track = guard.NATIVE_PREFILL
        run = self.folder.parent.parent
        argv = [*self.argv[:-4], '--prefill-mode', 'verifier',
                '--study-file', str(self.folder/'study.jsonl'), '--study-id', '59'*32]
        records = self.invocation(self.folder, run/'infer-engine', argv, 5)
        self.assertNotIn('load_and_generate_s', self.check(records))
        records['receipt.json'][0]['rows'] = 13
        with self.assertRaisesRegex(ValueError, 'worker receipt'):
            self.check(records)

    def test_instant_start_and_nonfatal_paging(self):
        del self.records['safety.jsonl'][0]
        for row in self.records['release.jsonl'][4:]:
            row['memory']['pswpin'] += 1
        self.assertEqual(self.check(self.records)['samples'], 16)

    def test_drain_can_reset_and_count_an_empty_bound_cgroup(self):
        dirty = release(109_500, 0)
        dirty['unit'].update(ActiveState='deactivating', SubState='stop', LoadState='loaded',
                             InvocationID=INVOCATION, ControlGroup=GROUP)
        dirty['cg'] = group(populated=1)
        first = self.records['release.jsonl'][0]
        first['cg'] = group(populated=0)
        first['unit'].update(LoadState='loaded', InvocationID=INVOCATION)
        # A reset can also come from the inventory, which is not independently
        # serialized, even when the persisted unit and resource state is clean.
        reset = release(108_500, 0)
        reset['cg'] = group(populated=0)
        initial = release(107_500, 1)
        initial['cg'] = group(populated=0)
        self.records['release.jsonl'][:0] = [initial, reset, dirty]
        self.assertEqual(self.check(self.records)['samples'], 20)

    def test_rejects_replaced_owner_command_and_environment(self):
        command = self.records['request.json'][0]['command']
        for field in ('--property=MemoryMax=53G', '--property=MemorySwapMax=0', 'CUDA_VISIBLE_DEVICES=0',
                      '--wait', str(self.binary), str(self.folder / 'boundary.jsonl')):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'unbound native worker command'):
                self.check(self.changed('request.json', (0, 'command', command.index(field)), 'replacement'))
        for name, path, value, reason in (
                ('request.json', (0, 'binary_sha256'), '00' * 32, 'worker command'),
                ('owner.json', (0, 'identity', 'boot_id'), 'other-boot', 'worker owner'),
                ('owner.json', (0, 'identity', 'starttime'), True, 'worker owner'),
                ('safety.jsonl', (1, 'cg', 'invocation'), '0' * 32, 'cgroup identity'),
                ('safety.jsonl', (2, 'cg', 'device'), 30, 'cgroup identity'),
                ('release.jsonl', (0, 'unit', 'InvocationID'), '0' * 32, 'replacement during native drain'),
                ('release.jsonl', (0, 'cg', 'group'), '/another.slice/' + UNIT, 'cgroup disappearance')):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, reason):
                self.check(self.changed(name, path, value))

    def test_rejects_unproven_grants_and_unsafe_samples(self):
        incomplete = dict(self.records, **{'safety.jsonl': self.records['safety.jsonl'][:-1]})
        with self.assertRaisesRegex(ValueError, 'incomplete native checkpoint'):
            self.check(incomplete)
        for name, path, value, reason in (
                ('request.json', (0, 'before', 'gpu_free_mib'), 1535, 'admission sample'),
                ('safety.jsonl', (1, 'pids'), [PID], 'unattributed'),
                ('safety.jsonl', (3, 'pids'), [], 'unattributed'),
                ('safety.jsonl', (3, 'phase'), 'R', 'misordered native checkpoint'),
                ('safety.jsonl', (3, 'memory', 'pswpin'), 6, 'host counter continuity'),
                ('safety.jsonl', (4, 'memory', 'pswpout'), 12, 'host counter continuity'),
                ('safety.jsonl', (4, 'memory', 'oom_kill'), 4, 'host counter continuity'),
                ('safety.jsonl', (3, 'memory', 'mem_available_bytes'), 8 * GIB - 1, 'live observation'),
                ('safety.jsonl', (3, 'observed'), 107.0, 'live observation'),
                ('safety.jsonl', (1, 'cg', 'populated'), 0, 'unattributed'),
                ('safety.jsonl', (1, 'cg', 'memory.current'), 53 * GIB + 1, 'cgroup limit'),
                ('safety.jsonl', (3, 'cg', 'memory.stat', 'pswpin'), 1, 'cgroup limit'),
                ('safety.jsonl', (3, 'cg', 'memory.swap.current'), 1, 'cgroup limit'),
                ('safety.jsonl', (4, 'cg', 'memory.events', 'oom'), 1, 'cgroup limit'),
                ('safety.jsonl', (5, 'cg', 'memory.swap.max'), 'max', 'cgroup limit')):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, reason):
                self.check(self.changed(name, path, value))

    def test_rejects_false_receipt_or_unproven_timing(self):
        for name, path, value, reason in (
                ('receipt.json', (0, 'rc'), False, 'worker receipt'),
                ('receipt.json', (0, 'rows'), 4, 'worker receipt'),
                ('receipt.json', (0, 'rows'), 13, 'worker receipt'),
                ('receipt.json', (0, 'bytes'), (4 << 20) + 1, 'worker receipt'),
                ('receipt.json', (0, 'elapsed_s'), 10.0, 'launch or exit timing'),
                ('receipt.json', (0, 'load_and_generate_s'), 0.1, 'worker receipt'),
                ('safety.jsonl', (3, 'observed'), 104.5, 'native load time'),
                ('safety.jsonl', (5, 'memory'), memory(105_500, gpu=1800, available=10), 'native output time'),
                ('safety.jsonl', (1, 'memory', 'end_ns'), 102_250_000_000, 'invalid native memory sample')):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, reason):
                self.check(self.changed(name, path, value))

    def test_rejects_unproven_release(self):
        for path, value, reason in (
                ((4, 'count'), 6, 'unsubstantiated'),
                ((0, 'count'), True, 'unsubstantiated'),
                ((4, 'memory', 'mem_available_bytes'), 52 * GIB - 1, 'unsubstantiated'),
                ((4, 'unit', 'ControlGroup'), GROUP, 'unsubstantiated'),
                ((4, 'unit', 'MainPID'), str(PID), 'unsubstantiated'),
                ((4, 'cg'), group(populated=0), 'reappeared')):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, reason):
                self.check(self.changed('release.jsonl', path, value))
        rows = self.records['release.jsonl']
        for suffix in ([], [release(120_500, 0)]):
            records = dict(self.records, **{'release.jsonl': (rows[:-1] if not suffix else rows + suffix)})
            with self.subTest(suffix=bool(suffix)), self.assertRaisesRegex(ValueError, 'native .*drain'):
                self.check(records)
        for i, row in enumerate(rows):
            rows[i] = release(110_500 + i * 250, row['count'])
        with self.assertRaisesRegex(ValueError, 'sampling cadence'):
            self.check(self.records)

    def test_final_cgroup_must_be_gone(self):
        for row in self.records['release.jsonl']:
            row['cg'] = group(populated=0)
        with self.assertRaisesRegex(ValueError, 'incomplete native drain'):
            self.check(self.records)

    def test_reports_malformed_proof_without_contents(self):
        for payload in (b'{"private-placeholder":\n', b'{"x":0,"x":1}\n', b'{"x":1e500}\n', b'{}'):
            self.write(self.records)
            (self.folder / 'owner.json').write_bytes(payload)
            with self.subTest(payload=payload), self.assertRaises(ValueError) as caught:
                verify(self.folder, self.binary, self.argv, BINARY_SHA, BOOT, track=self.track)
            self.assertNotIn('private-placeholder', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
