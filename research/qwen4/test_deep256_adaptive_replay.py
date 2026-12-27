import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
N = 40 * 256


def bits(x):
    return struct.unpack('<I', struct.pack('<f', x))[0]


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


def digest(values):
    h = 14695981039346656037
    for value in values:
        for byte in struct.pack('<I', value & 0xffffffff):
            h = ((h ^ byte) * 1099511628211) & 0xffffffffffffffff
    return h


def fixture(swap=False, exchange=False, lag=False):
    slots = [-1] * N
    pin = [0] * N
    for layer in range(40):
        for expert in range(8):
            p = layer * 256 + expert
            slots[p] = layer * 8 + expert
            pin[p] = 1
    usage = [0.0] * N
    ram = [0] * N
    if exchange:
        ram[8] = 1
    if swap:
        pin[7] = 0
        usage[8] = 38.5
    events = [f'INIT 1 40 256 320 2 4 {bits(.7)} {bits(1.5)} 96 10',
              'SLOTS ' + ' '.join(map(str, slots)),
              'RAM ' + ' '.join(map(str, ram)),
              'PIN ' + ' '.join(map(str, pin)),
              'USAGE ' + ' '.join(str(bits(x)) for x in usage)]
    routes = []
    seq = 0

    def window(width):
        nonlocal seq
        events.append(f'PRE {seq} {digest(slots)}')
        seq += 1
        parts = 2 if width == 12 else 1
        w = width // parts
        for layer in range(40):
            for _ in range(parts):
                experts = list(range(8))
                if swap and layer == 0 and slots[8] >= 0:
                    experts[-1] = 8
                entries = ' '.join(f'{expert}:{w}:{int(slots[layer * 256 + expert] >= 0)}'
                                   for expert in experts)
                misses = sum(slots[layer * 256 + expert] < 0 for expert in experts)
                routes.append(f'{layer} {w} 8 {misses} | {entries}')
                for expert in experts:
                    p = layer * 256 + expert
                    usage[p] = f32(usage[p] + w)

    for width in (1, 2, 3, 4, 5, 6, 12):
        window(width)
    rnd = 0
    for request in range(24):
        events.extend((f'REQUEST {request}', 'DRAIN'))
        if swap and request == 4 and not lag:
            events.append('APPLY 1 0 1')
            slots[8] = 7
        count = 3 if lag and request == 3 else 1
        hits = 0
        for _ in range(count):
            if lag and rnd == 5:
                events.append('APPLY 0 2 1')
                slots[8] = 7
            hits += 319 if swap and slots[7] == -1 and slots[8] == -1 else 320
            window(1)
            rnd += 1
            events.append(f'DEC {rnd} 1')
            if rnd % 4 == 0:
                selected = int(swap and rnd == 4)
                events.append(f'ROUND {rnd} {digest([bits(x) for x in usage])} {selected} {selected}')
                if selected:
                    events.append(f'SWAP 8 7 7 {bits(1.5)} {2 if exchange else 1}')
                    slots[7] = -1
                usage[:] = [f32(x * f32(.7)) for x in usage]
        pending = int(swap and not lag and rnd == 4)
        events.append(f'END {request} {hits} {count * 320} 0 {pending}')
    return events, routes


class AdaptiveReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.exe = Path(cls.tmp.name) / 'replay'
        subprocess.run(['c++', '-std=c++20', '-O3', '-fno-fast-math', '-ffp-contract=off',
                        str(HERE / 'deep256_adaptive_replay.cpp'), '-o', str(cls.exe)], check=True)

    def run_replay(self, events, routes):
        with tempfile.TemporaryDirectory() as d:
            ev, rt = Path(d) / 'events', Path(d) / 'routes'
            ev.write_text('\n'.join(events) + '\n', encoding='ascii')
            rt.write_text('\n'.join(routes) + '\n', encoding='ascii')
            return subprocess.run([str(self.exe), str(ev), str(rt)], capture_output=True, text=True)

    def test_complete_zero_swap_with_split_startup_and_decay(self):
        events, routes = fixture()
        result = self.run_replay(events, routes)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output['windows'], 31)
        self.assertEqual(output['decode_windows'], 24)
        self.assertEqual(output['stock'][1]['lookups'], 320)
        self.assertEqual(output['stock'], output['gain_2'])
        self.assertEqual(output['strata'][0]['stock']['hits'], 16 * 320)

    def test_gain_boundary_and_forced_landing(self):
        events, routes = fixture(swap=True)
        result = self.run_replay(events, routes)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output['stock'][3]['h2d_bytes'], 1703936)
        self.assertEqual(output['gain_2'][3]['h2d_bytes'], 0)
        self.assertEqual(output['gain_2'][4]['cpu_jobs'], 1)
        self.assertEqual(output['stock'][3]['useful_arrivals'], 1)
        self.assertEqual(output['stock'][4]['forced_landings'], 1)
        self.assertEqual(output['gain_2'][4]['forced_landings'], 0)
        for old, new in (('APPLY 1 0 1', 'APPLY 1 1 1'),
                         (f'SWAP 8 7 7 {bits(1.5)} 1', f'SWAP 8 7 6 {bits(1.5)} 1')):
            bad = events.copy()
            bad[bad.index(old)] = new
            self.assertNotEqual(self.run_replay(bad, routes).returncode, 0)

    def test_lag_two_landing(self):
        events, routes = fixture(swap=True, lag=True)
        result = self.run_replay(events, routes)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output['stock'][3]['cpu_rows'], 1)
        self.assertEqual(output['stock'][3]['h2d_bytes'], 1703936)
        bad = events.copy()
        bad.remove('APPLY 0 2 1')
        self.assertNotEqual(self.run_replay(bad, routes).returncode, 0)

    def test_staged_exchange(self):
        events, routes = fixture(swap=True, exchange=True)
        result = self.run_replay(events, routes)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output['stock'][3]['d2h_bytes'], 1703936)
        self.assertEqual(output['gain_2'][3]['d2h_bytes'], 0)
        bad = events.copy()
        old = f'SWAP 8 7 7 {bits(1.5)} 2'
        bad[bad.index(old)] = f'SWAP 8 7 7 {bits(1.5)} 1'
        self.assertNotEqual(self.run_replay(bad, routes).returncode, 0)

    def test_rejects_corruption_and_missing_boundaries(self):
        events, routes = fixture()
        mutations = []
        def changed(old, new):
            data = events.copy()
            data[data.index(old)] = new
            return data
        mutations.append((changed('DRAIN', 'ERROR'), routes))
        mutations.append((changed('PRE 0 ' + events[5].split()[-1], 'PRE 1 ' + events[5].split()[-1]), routes))
        mutations.append((changed('END 0 320 320 0 0', 'END 0 319 320 0 0'), routes))
        mutations.append((events[:-1], routes))
        mutations.append((events + ['DRAIN'], routes))
        mutations.append((events[:events.index('DRAIN')] + ['DRAIN'] + events[events.index('DRAIN'):], routes))
        duplicate = events.copy()
        duplicate[1] = duplicate[1].replace('SLOTS 0 1 ', 'SLOTS 1 1 ')
        mutations.append((duplicate, routes))
        mutations.append((events, routes[:-1]))
        bad = routes.copy(); bad[0] = bad[0].replace('0:1:1', '0:1:0'); mutations.append((events, bad))
        bad = routes.copy(); bad[0] = bad[0].replace('0:1:1', '0:1:2'); mutations.append((events, bad))
        for ev, rt in mutations:
            with self.subTest(event=ev[-1], route_count=len(rt)):
                self.assertNotEqual(self.run_replay(ev, rt).returncode, 0)


if __name__ == '__main__':
    unittest.main()
