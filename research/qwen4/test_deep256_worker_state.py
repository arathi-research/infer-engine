"""Tiny host-only streams; no model, device, or private fixture required."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from deep256_panel import Invalid
from deep256_replay import _split
from deep256_replay_fixture import SPLIT
import deep256_worker_state as state


# Keep the last two rows of selected native records, including the incomplete
# KV page, moving spare and single occupied index tail. No large files in CI.
def scaled_records():
    wanted = {('k', 3), ('pooled', 3), ('tail', 3), ('draft_v_scale', 40), ('ple', -1)}
    for name, layer, positions, width in state._records():
        if (name, layer) in wanted and positions[-1] >= SPLIT - 1:
            yield name, layer, positions[-2:], width


class Capture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dirs = {arm: Path(tmp.name) / arm for arm in ('S1', 'R', 'S2')}
        self.records = tuple(scaled_records())
        self.workers = {}
        for number, (arm, directory) in enumerate(self.dirs.items(), 1):
            directory.mkdir(mode=0o700)
            self.workers[arm] = f'{number:064x}'
            header = ' '.join(['replay31-v1', arm, self.workers[arm], *(['a' * 64] * 5)])
            path = directory / 'input.txt'
            path.touch(mode=0o600)
            path.write_text(header + '\n')
            self.capture(arm)

    def capture(self, arm, **changes):
        path = self.dirs[arm] / 'capture.bin'
        path.touch(mode=0o600)
        digest = hashlib.sha256()
        with path.open('wb') as stream:
            stream.write(f'replay31-state-v1 {arm} {self.workers[arm]}\n'.encode())
            for name, _, positions, width in self.records:
                data = bytearray(len(positions) * width)
                for at in changes.get(name, ()):
                    data[at] = 1
                digest.update(data)
                stream.write(hashlib.sha256(data).hexdigest().encode())
                stream.write(data)
        return digest.hexdigest()

    def observe(self):
        with state._captures(self.dirs, ('S1', 'R', 'S2')) as files:
            return state._compare(files, self.records)

    def test_exact_capture_and_first_logical_byte_per_control(self):
        expected = self.capture('R')
        observations = self.observe()
        self.assertEqual(observations['R']['restored'], expected)
        self.assertEqual(observations['R']['differences'], dict(capture=None, S1=None, S2=None))
        s1 = self.capture('S1', k=[511, 512], tail=[0])
        s2 = self.capture('S2', draft_v_scale=[-1])
        rows = self.observe()
        self.assertEqual(rows['S1'], dict(capture=s1))
        self.assertEqual(rows['S2'], dict(capture=s2))
        self.assertEqual(_split(rows['S1'], rows['R'], rows['S2']), dict(
            capture=None, S1=dict(component='k', layer=3, position=SPLIT - 2, byte=511),
            S2=dict(component='draft_v_scale', layer=40, position=SPLIT - 1, byte=15)))

    def test_spare_block_starts_and_global_state(self):
        self.capture('R', pooled=[511])
        self.capture('S1', pooled=[511, 512])
        self.capture('S2', pooled=[511], ple=[-1])
        rows = self.observe()
        self.assertEqual(_split(rows['S1'], rows['R'], rows['S2']), dict(
            capture=None, S1=dict(component='pooled', layer=3, position=SPLIT - 1, byte=0),
            S2=dict(component='ple', layer=-1, position=SPLIT, byte=294911)))

    def test_late_damage_cannot_masquerade_as_drift(self):
        self.capture('S1', tail=[1])
        path = self.dirs['S1'] / 'capture.bin'
        good = path.read_bytes()
        for bad in (good[:-1], good + b'x', good[:-1] + b'x'):
            path.write_bytes(bad)
            with self.assertRaises(Invalid):
                self.observe()
        path.write_bytes(good)
        # Even a complete scaled stream must fail the full production reader.
        with self.assertRaises(Invalid):
            state.split_observations(self.dirs)
        with self.assertRaises(Invalid):
            state.validate_capture(self.dirs['S1'], 'S1')

    def test_no_reused_workers_unsafe_files_or_direct_failures(self):
        path = self.dirs['R'] / 'capture.bin'
        path.write_bytes((self.dirs['S2'] / 'capture.bin').read_bytes())
        with self.assertRaises(Invalid):
            self.observe()
        self.capture('R')
        source = self.dirs['R'] / 'input.txt'
        header = source.read_text()
        source.write_text(header.replace(self.workers['R'], self.workers['S1']))
        with self.assertRaises(Invalid):
            self.observe()
        source.write_text(header)
        path.chmod(0o644)
        with self.assertRaises(Invalid):
            self.observe()
        path.chmod(0o600)
        (self.dirs['R'] / 'difference.json').touch(mode=0o600)
        with self.assertRaises(Invalid):
            self.observe()


if __name__ == '__main__':
    unittest.main()
